from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import onnxruntime as ort
from PIL import Image
import io

app = FastAPI()

# CORS config
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Config
# MODEL_PATH = "./models/resnet50_skin_final_1.onnx"
MODEL_PATH = "./models/resnet50_skin_final.onnx"
# MODEL_PATH = "./models/best_direct_medsam2.onnx"

# Disease classes
DISEASE_CLASSES = [
    "Acne",
    "Eczema",
    "Normal",
    "Psoriasis"
]

# Load model
session = None
input_name = None
output_name = None

@app.post("/analyze-classification")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image file
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if not already
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize to expected input size (224x224)
        image = image.resize((224, 224))
        
        # Convert PIL image to numpy array
        image_array = np.array(image).astype(np.float32)
        
        # Normalize pixel values to [0, 1]
        image_array = image_array / 255.0
        
        # Convert from HWC to CHW format (channels first)
        image_array = np.transpose(image_array, (2, 0, 1))
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        # Run inference
        results = session.run(output_name, {input_name: image_array})
        predictions = results[0][0]  # Get first batch result
        
        # Get the predicted class and confidence
        predicted_class_idx = np.argmax(predictions)
        confidence = float(predictions[predicted_class_idx])
        
        # Get disease name
        disease_name = DISEASE_CLASSES[predicted_class_idx]
        
        return {
            "disease": disease_name,
            "confidence": confidence
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.on_event("startup")
def startup_event():
    load_model(MODEL_PATH)

def load_model(path=MODEL_PATH):
    global session, input_name, output_name
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = [o.name for o in session.get_outputs()]
    print(f"Model loaded: {path}")

# fastapi dev main.py