from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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
MODEL_PATH = "./models/best_direct_medsam2.onnx"

# Load model
session = None
input_name = None
output_name = None

@app.post("/analyze-segmentation")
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
        
        # Resize to expected input size (1024x1024)
        image = image.resize((1024, 1024))
        
        # Convert PIL image to numpy array
        image_array = np.array(image).astype(np.float32)
        
        # Normalize pixel values to [0, 1]
        image_array = image_array / 255.0
        
        # Convert from HWC to CHW format (channels first)
        image_array = np.transpose(image_array, (2, 0, 1))
        
        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)
        
        # Debug: Print actual shape before inference
        print(f"Input shape being sent to model: {image_array.shape}")
        
        # Run inference
        results = session.run(output_name, {input_name: image_array})
        output_mask = results[0]  # Get the segmentation mask
        
        print(f"Output shape: {output_mask.shape}")
        
        # Process the segmentation mask
        if len(output_mask.shape) == 4:  # [batch, channels, height, width]
            mask = output_mask[0, 0]  # Get first batch, first channel
        elif len(output_mask.shape) == 3:  # [batch, height, width]
            mask = output_mask[0]  # Get first batch
        else:
            mask = output_mask
        
        # Normalize mask to 0-255 range
        mask_normalized = ((mask - mask.min()) / (mask.max() - mask.min()) * 255).astype(np.uint8)
        
        # Convert to PIL Image
        result_image = Image.fromarray(mask_normalized, mode='L')
        
        # Convert to base64 for JSON response
        buffer = io.BytesIO()
        result_image.save(buffer, format='PNG')
        buffer.seek(0)
        
        return StreamingResponse(
            buffer, 
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=segmentation_mask.png"}
        )
        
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
    print(f"Input name: {input_name}")
    print(f"Expected input shape: {session.get_inputs()[0].shape}")
    print(f"Output names: {output_name}")
    for i, output in enumerate(session.get_outputs()):
        print(f"Output {i}: {output.name}, shape: {output.shape}")

# fastapi dev main.py