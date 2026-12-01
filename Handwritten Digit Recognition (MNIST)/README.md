# MNIST Handwritten Digit Recognition API

A handwritten digit recognition API built with **Python, TensorFlow/Keras, OpenCV, and FastAPI**. The project uses a Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize handwritten digits from `0` to `9`.

The API accepts an uploaded image, preprocesses it into the format expected by the trained model, and returns the predicted digit with its confidence score.

## Features

- CNN model trained on the MNIST handwritten digit dataset.
- FastAPI endpoint for image-based digit prediction.
- Image preprocessing using OpenCV and NumPy.
- Uploaded images are converted to grayscale and resized to `28 × 28` pixels.
- Pixel values are normalized to the range `0–1`.
- Prediction response includes the uploaded filename, predicted digit, and confidence percentage.
- Interactive API documentation through Swagger UI and ReDoc.

## Repository Location

This project is inside the following folder in the GitHub repository:

`ML-Model/Handwritten Digit Recognition (MNIST)/`

GitHub project folder:
[Handwritten Digit Recognition (MNIST)](https://github.com/dhyeyngohel2468-ui/ML-Model/tree/main/Handwritten%20Digit%20Recognition%20%28MNIST%29)

## Project Structure

```text
ML-Model/
└── Handwritten Digit Recognition (MNIST)/
    │
    ├── models/
    │   └── mnist_model.keras
    │
    ├── test_images/
    │   └── # Test images
    │
    ├── app.py
    ├── train.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore
```

> The trained model is stored at `models/mnist_model.keras`, relative to the `Handwritten Digit Recognition (MNIST)` project directory. The API loads the model from this path, so keep the folder and filename unchanged unless you also update the path in `app.py`.

## Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – CNN model creation, training, and prediction.
- **FastAPI** – REST API framework.
- **OpenCV** – Image decoding and resizing.
- **NumPy** – Image array processing.
- **Uvicorn** – ASGI server used to run the API.
- **MNIST** – Handwritten digit dataset.

## Model Architecture

The project uses a Sequential Convolutional Neural Network (CNN) with the following layers:

1. Conv2D – 32 filters, `3 × 3` kernel, ReLU activation.
2. MaxPooling2D – `2 × 2` pool size.
3. Conv2D – 64 filters, `3 × 3` kernel, ReLU activation.
4. MaxPooling2D – `2 × 2` pool size.
5. Conv2D – 64 filters, `3 × 3` kernel, ReLU activation.
6. Flatten.
7. Dense – 128 units, ReLU activation.
8. Dropout – 0.5.
9. Dense – 10 units, Softmax activation.

The model is compiled using the Adam optimizer, categorical cross-entropy loss, and accuracy as its evaluation metric.

### Training Configuration

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Number of classes | 10 |
| Epochs | 10 |
| Batch size | 64 |
| Validation split | 20% |
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |
| Output activation | Softmax |

The training script evaluates the model on the MNIST test dataset and saves the trained model to `models/mnist_model.keras`.

## Installation and Setup

### 1. Clone the GitHub repository

```bash
git clone https://github.com/dhyeyngohel2468-ui/ML-Model.git
```

### 2. Navigate to the MNIST project folder

Run this command from the directory where you cloned the repository:

```bash
cd "ML-Model/Handwritten Digit Recognition (MNIST)"
```

All commands below should be run from this project directory.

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

Before starting the API, make sure the trained model exists at:

```text
models/mnist_model.keras
```

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

### API Documentation

Once the server is running, open:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc

You can use Swagger UI to upload an image and test the prediction endpoint directly from your browser.

## API Endpoints

### 1. Home

| Detail | Value |
|---|---|
| Method | `GET` |
| Endpoint | `/` |
| Description | Returns a welcome message. |

Example response:

```json
{
  "Message": "This is a MNIST Digit Recognition API."
}
```

### 2. Predict Digit

| Detail | Value |
|---|---|
| Method | `POST` |
| Endpoint | `/predict` |
| Input | Image file (`multipart/form-data`) |
| Form field | `file` |

This endpoint accepts an image, preprocesses it, passes it to the CNN model, and returns the predicted digit and confidence percentage.

Example using cURL (run from the project directory):

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@test_images/digit.png"
```

Example response:

```json
{
  "file_name": "digit.png",
  "prediction": 7,
  "confidence": 98.65
}
```

The response above is an illustrative example. Actual predictions and confidence values depend on the uploaded image.

## Image Preprocessing

Before prediction, the uploaded image goes through these steps:

1. Read the uploaded image bytes.
2. Decode the image using OpenCV in grayscale mode.
3. Resize the image to `28 × 28` pixels.
4. Convert the image array to `float32`.
5. Normalize pixel values by dividing by `255.0`.
6. Reshape the image to `(1, 28, 28, 1)` to match the model input shape.

The processed image is passed to the model. The class with the highest predicted probability is selected, and its probability is returned as a percentage.

## Training the Model (Optional)

The pre-trained model is expected to be available in the `models` folder when running the API. If you want to train the model again, run this command from the project directory:

```bash
python train.py
```

The training script:

- Loads the MNIST dataset through Keras.
- Reshapes and normalizes the training and testing images.
- Converts labels into categorical format.
- Builds and compiles the CNN.
- Trains for 10 epochs with a batch size of 64 and a 20% validation split.
- Evaluates the model on the test dataset.
- Saves the trained model to `models/mnist_model.keras`.

The MNIST dataset may need to be downloaded the first time the training script is run.

## Requirements

The dependencies are listed in `requirements.txt`:

- TensorFlow
- Keras
- NumPy
- OpenCV
- FastAPI
- Uvicorn
- Python Multipart

Install all dependencies with:

```bash
pip install -r requirements.txt
```

## Notes

- Run commands from the `Handwritten Digit Recognition (MNIST)` directory.
- The model must be present at `models/mnist_model.keras` before starting the API.
- The `/predict` endpoint expects an uploaded image under the form field name `file`.
- The API resizes uploaded images to `28 × 28`; it does not perform additional digit cropping or centering.
- The confidence value is the selected class probability expressed as a percentage. It is not a guarantee that the prediction is correct.
- The local `venv/` directory and `__pycache__/` files should not be committed to GitHub.

## Future Improvements

- Add stronger validation for unsupported or unreadable image files.
- Improve preprocessing for images with different backgrounds, digit sizes, and orientations.
- Add automated API tests.
- Deploy the API so it can be accessed outside the local machine.
- Build a frontend for drawing or uploading handwritten digits.

---

**Built with Python, CNN, TensorFlow/Keras, and FastAPI.**
