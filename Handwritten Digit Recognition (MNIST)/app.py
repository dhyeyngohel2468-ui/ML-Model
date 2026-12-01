from fastapi import FastAPI, HTTPException, UploadFile, File
from keras.models import load_model
import cv2
import numpy as np


app = FastAPI()
model = load_model("models/mnist_model.keras")

def preprocess_image(image_bytes):

    image_array = np.frombuffer(image_bytes, np.uint8)

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to read image. Check the image path.")

    image = cv2.resize(image, (28, 28))

    image = image.astype('float32') / 255.0

    image = np.reshape(image, (1, 28, 28, 1))

    return image


@app.get('/')
def home():
    return {'Message': 'This is a MNIST Digit Recognition API.'}

@app.post('/predict')
async def predict(file:UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        predictions = model.predict(processed_image)
        predicted_index = int(np.argmax(predictions[0]))
        
        confidence = float(predictions[0][predicted_index])
        
        return {
            'file_name': file.filename,
            'prediction': predicted_index,
            'confidence': round(confidence*100, 2)
        }
    except Exception as e:
        raise HTTPException(
            status_code = 500,
            detail = f"Something Went Wrong {str(e)}"
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail = str(e)
        )
    
