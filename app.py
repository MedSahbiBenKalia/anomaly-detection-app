import os
import uuid
import threading
import json
import cv2
from flask import Flask, request, jsonify, render_template, redirect, url_for
from werkzeug.utils import secure_filename
from pipeline import DentalPipeline

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'outputs')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Keep pipeline instance global so models stay in memory
pipe = DentalPipeline(
    seg_model_path=os.path.join('models', 'best_resnet34.pth'),
    cls_model_path=os.path.join('models', 'dental_best.pt')
)

# Load immediately on startup
# Currently, models are empty but we should handle it gracefully if they miss or are slow to load.
# In a real production system, this could be lazy loaded or checked on first request.
try:
    pipe.load_models()
except Exception as e:
    print(f"Warning: Failed to load models on startup: {e}")

# In-memory status tracking for async tasks: { image_id: 'processing' | 'done' | 'error' }
tasks_status = {}

def process_image_task(image_id, filepath, output_dir):
    try:
        pipe.process_image(filepath, output_dir)
        tasks_status[image_id] = 'done'
    except Exception as e:
        print(f"Error processing image {image_id}: {e}")
        tasks_status[image_id] = f'error: {str(e)}'

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file element'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file:
        original_filename = secure_filename(file.filename)
        # Create unique ID and folder
        image_id = str(uuid.uuid4())
        output_dir = os.path.join(app.config['UPLOAD_FOLDER'], image_id)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save file
        filepath = os.path.join(output_dir, 'original.jpg')
        file.save(filepath)
        
        # Save meta.json
        meta_path = os.path.join(output_dir, 'meta.json')
        with open(meta_path, 'w') as f:
            json.dump({'original_filename': original_filename}, f)
        
        # Start background task
        tasks_status[image_id] = 'processing'
        thread = threading.Thread(target=process_image_task, args=(image_id, filepath, output_dir))
        thread.start()
        
        return jsonify({'image_id': image_id}), 200

@app.route('/status/<image_id>', methods=['GET'])
def status(image_id):
    status = tasks_status.get(image_id, 'not_found')
    return jsonify({'status': status})

@app.route('/dashboard/<image_id>', methods=['GET'])
def dashboard(image_id):
    output_dir = os.path.join(app.config['UPLOAD_FOLDER'], image_id)
    results_path = os.path.join(output_dir, 'results.json')
    
    if not os.path.exists(results_path):
        return "Results not found. The pipeline might have failed or not finished.", 404
        
    with open(results_path, 'r') as f:
        data = json.load(f)
        
    results = data.get('teeth', [])
    # Sort results by tooth_id
    results = sorted(results, key=lambda x: x['tooth_id'])
    
    return render_template('dashboard.html', image_id=image_id, results=results)

def generate_ground_truth_image(image_id, output_dir):
    gt_path = os.path.join(output_dir, 'ground_truth.jpg')
    if os.path.exists(gt_path):
        return True
        
    meta_path = os.path.join(output_dir, 'meta.json')
    if not os.path.exists(meta_path):
        return False
        
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    original_filename = meta.get('original_filename')
    if not original_filename:
        return False
        
    json_path = 'labels/train_quadrant_enumeration_disease.json'
    if not os.path.exists(json_path):
        json_path = 'train_quadrant_enumeration_disease.json'
        
    if not os.path.exists(json_path):
        return False
        
    with open(json_path, 'r') as f:
        coco = json.load(f)
        
    coco_image_id = None
    for img in coco.get('images', []):
        if img.get('file_name') == original_filename:
            coco_image_id = img.get('id')
            break
            
    if coco_image_id is None:
        return False
        
    categories = {cat['id']: cat['name'] for cat in coco.get('categories_3', [])}
    orig_img_path = os.path.join(output_dir, 'original.jpg')
    img = cv2.imread(orig_img_path)
    if img is None:
        return False
        
    annotations = [ann for ann in coco.get('annotations', []) if ann.get('image_id') == coco_image_id]
    
    BBOX_COLORS = {
        'Impacted': (0, 165, 255),
        'Caries': (0, 255, 0),
        'Periapical Lesion': (255, 0, 0),
        'Deep Caries': (0, 0, 255),
    }
    
    for ann in annotations:
        cat_id = ann.get('category_id_3')
        disease_name = categories.get(cat_id, 'Unknown')
        if disease_name == 'Normal': continue
        
        bbox = ann.get('bbox')
        if not bbox or len(bbox) != 4: continue
        
        x, y, w, h = [int(v) for v in bbox]
        color = BBOX_COLORS.get(disease_name, (200, 200, 200))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
        
        label = f"GT: {disease_name}"
        font_scale = max(0.7, min(1.2, w / 150))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(y - 4, th + 2)
        cv2.rectangle(img, (x, ty - th - 2), (x + tw + 2, ty + 2), color, -1)
        cv2.putText(img, label, (x + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
        
    cv2.imwrite(gt_path, img)
    return True

@app.route('/compare/<image_id>', methods=['GET'])
def compare(image_id):
    output_dir = os.path.join(app.config['UPLOAD_FOLDER'], image_id)
    has_gt = generate_ground_truth_image(image_id, output_dir)
    
    return render_template('compare.html', image_id=image_id, has_gt=has_gt)

@app.route('/history', methods=['GET'])
def history():
    outputs_dir = app.config['UPLOAD_FOLDER']
    analyses = []
    if os.path.exists(outputs_dir):
        for d in os.listdir(outputs_dir):
            dir_path = os.path.join(outputs_dir, d)
            if os.path.isdir(dir_path):
                meta_path = os.path.join(dir_path, 'meta.json')
                if os.path.exists(meta_path):
                    with open(meta_path, 'r') as f:
                        meta = json.load(f)
                        analyses.append({
                            'id': d,
                            'name': meta.get('custom_name', meta.get('original_filename', d)),
                            'original_filename': meta.get('original_filename', d)
                        })
    return render_template('history.html', analyses=analyses)

@app.route('/rename/<image_id>', methods=['POST'])
def rename(image_id):
    new_name = request.form.get('new_name')
    if not new_name:
        return jsonify({'error': 'No name provided'}), 400
        
    output_dir = os.path.join(app.config['UPLOAD_FOLDER'], image_id)
    meta_path = os.path.join(output_dir, 'meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        meta['custom_name'] = new_name
        with open(meta_path, 'w') as f:
            json.dump(meta, f)
            
    return redirect(url_for('history'))

if __name__ == '__main__':
    app.run(debug=True)
