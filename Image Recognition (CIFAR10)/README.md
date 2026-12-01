# CIFAR-10 Image Classification API

An image classification project built using **Python, TensorFlow/Keras, OpenCV, and FastAPI**. This project uses a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset to classify images into 10 different categories.

The API accepts an uploaded image, preprocesses it into the format expected by the trained model, and returns the predicted class along with its confidence score.

## Features

- CNN-based image classification using the CIFAR-10 dataset.
- FastAPI endpoint for image-based predictions.
- Image preprocessing using OpenCV and NumPy.
- Classification across 10 different object categories.
- Prediction response containing the predicted class and confidence score.
- Interactive API documentation through Swagger UI and ReDoc.

## Dataset Information

The CIFAR-10 dataset consists of 60,000 colour images divided into 10 classes.

- 50,000 training images.
- 10,000 testing images.
- Image dimensions: 32 × 32 pixels.
- Number of classes: 10.

### CIFAR-10 Classes

| Class ID | Category |
|---|---|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

## Project Structure

```text
ML-Model/
└── CIFAR-10 Image Classification/
    │
    ├── models/
    │   └── cifar10_model.keras
    │
    ├── test_images/
    │
    ├── app.py
    ├── train.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore
```

*Update the model filename and folder names above if your actual project uses different names.*

## Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – CNN model development and training.
- **FastAPI** – REST API framework.
- **OpenCV** – Image processing.
- **NumPy** – Numerical and image array operations.
- **Uvicorn** – ASGI server.
- **CIFAR-10** – Image classification dataset.

## Model Architecture

The project uses a Convolutional Neural Network (CNN) for image classification.

CNNs are particularly useful for image recognition because they learn spatial features such as edges, textures, shapes, and object patterns.

The model architecture should be documented here according to the actual layers implemented in `train.py`.

## Training Configuration

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Training images | 50,000 |
| Testing images | 10,000 |
| Image dimensions | 32 × 32 |
| Number of classes | 10 |
| Optimizer | As configured in training script |
| Loss function | As configured in training script |
| Epochs | As configured in training script |

The training script loads the CIFAR-10 dataset, preprocesses the images, trains the CNN, evaluates its performance, and saves the trained model.

## Installation and Setup

### 1. Clone the GitHub repository

```bash
git clone https://github.com/dhyeyngohel2468-ui/ML-Model.git
```

### 2. Navigate to the CIFAR-10 project directory

```bash
cd "ML-Model/Image Recognition (CIFAR10)"
```

Run all the following commands from this project directory.

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the API

Make sure the trained model is available in the `models` directory.

Start the FastAPI application:

```bash
uvicorn app:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

### API Documentation

Once the server is running, open:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc

You can use Swagger UI to upload an image and test the classification endpoint directly from your browser.

## API Endpoints

### 1. Home

| Detail | Value |
|---|---|
| Method | `GET` |
| Endpoint | `/` |
| Description | Returns the API welcome message. |

### 2. Image Classification

| Detail | Value |
|---|---|
| Method | `POST` |
| Endpoint | `/predict` |
| Input | Image file |
| Content type | `multipart/form-data` |

The prediction endpoint accepts an image, preprocesses it, passes it to the trained CNN model, and returns the predicted category and confidence score.

Example cURL request (adjust the endpoint and form field to match `app.py`):

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@test_images/sample.png"
```

Example response (illustrative):

```json
{
  "prediction": "Cat",
  "confidence": 96.45
}
```

Actual response fields and values depend on the implementation and uploaded image.

## Image Preprocessing

The uploaded image must be converted into the input format expected by the trained model.

Typical preprocessing steps for CIFAR-10 include:

1. Read the uploaded image.
2. Decode the image using OpenCV.
3. Convert the image into the expected colour format.
4. Resize the image to 32 × 32 pixels.
5. Convert pixel values into the expected numerical format.
6. Normalize the image if required by the model.
7. Reshape the image to match the model's input dimensions.

The processed image is then passed to the CNN model for classification.

## Training the Model (Optional)

To train the model again, run:

```bash
python train.py
```

The training script is responsible for:

- Loading the CIFAR-10 dataset.
- Preprocessing training and testing images.
- Building and compiling the CNN.
- Training the model.
- Evaluating model performance.
- Saving the trained model in the models directory.

## Requirements

Project dependencies are listed in `requirements.txt`.

Install them using:

```bash
pip install -r requirements.txt
```

## Notes

- The trained model must be available at the path configured in `app.py`.
- Run commands from the CIFAR-10 project directory.
- Input images should be compatible with the preprocessing implemented by the API.
- Confidence scores represent model prediction probabilities and are not guarantees of correctness.
- The local `venv/` and `__pycache__/` directories should not be committed to GitHub.

## Future Improvements

- Improve image preprocessing and input validation.
- Add automated API tests.
- Deploy the API for public access.
- Develop a frontend for uploading images.
- Experiment with deeper CNN architectures and data augmentation.

---

**Built with Python, CNN, TensorFlow/Keras, and FastAPI.**
