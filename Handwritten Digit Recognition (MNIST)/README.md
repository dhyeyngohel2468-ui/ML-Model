# MNIST Handwritten Digit Recognition API

A handwritten digit recognition project built with **Python, TensorFlow/Keras, OpenCV, and FastAPI**. It uses a Convolutional Neural Network (CNN) trained on the MNIST dataset to predict the digit shown in an uploaded image.

The API accepts an image file, preprocesses it into the format expected by the trained model, and returns the predicted digit along with its confidence score.

## Features

- CNN model trained on the MNIST handwritten digit dataset.
- FastAPI endpoint for image-based digit prediction.
- Image preprocessing using OpenCV and NumPy.
- Uploaded images are converted to grayscale and resized to `28 × 28` pixels.
- Pixel values are normalized to the range `0–1`.
- Prediction response includes the uploaded filename, predicted digit, and confidence percentage.
- Interactive API documentation provided by FastAPI.

## Project Structure

```text
MNIST-API/
│
├── models/
│   └── mnist_model.keras
│
├── test_images/
│   └── # Test images (if provided)
│
├── venv/
│   └── # Python virtual environment (local; not required in Git)
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

> **Important:** The API loads the model from `models/mnist_model.keras`. Keep this filename and folder path consistent with the path used in `app.py`.

## Technologies Used

- **Python** – Main programming language.
- **TensorFlow / Keras** – CNN model creation, training, and prediction.
- **FastAPI** – REST API framework.
- **OpenCV** – Image decoding, grayscale conversion, and resizing.
- **NumPy** – Image array processing.
- **Uvicorn** – ASGI server used to run the API.
- **MNIST** – Dataset of handwritten digits from 0 to 9.

## Model Architecture

The model is a Sequential CNN with the following layers:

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
| Validation split | 20% of training data |
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |
| Output activation | Softmax |

The training script evaluates the model on the MNIST test dataset and saves the trained model to `models/mnist_model.keras`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
```

Replace the placeholders with your repository URL and project folder name. If you already have the project locally, open a terminal in the project directory instead.

### 2. Create a virtual environment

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

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the API

Make sure the trained model exists at:

```text
models/mnist_model.keras
```

Start the FastAPI application using Uvicorn:

```bash
uvicorn app:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### API Documentation

FastAPI provides interactive documentation at:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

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

Example using cURL:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@test_images/digit.png"
```

Example response:

```json
{
  "file_name": "digit.png",
  "prediction": 7,
  "confidence": 98.65
}
```

The response above is an illustrative example; actual predictions and confidence values depend on the uploaded image.

## Image Preprocessing

Before prediction, the uploaded image goes through these steps:

1. Read the uploaded image bytes.
2. Decode the image using OpenCV in grayscale mode.
3. Resize the image to `28 × 28` pixels.
4. Convert the image array to `float32`.
5. Normalize pixel values by dividing by `255.0`.
6. Reshape the image to `(1, 28, 28, 1)` to match the model input shape.

The processed image is then passed to the model for prediction. The class with the highest predicted probability is selected, and its probability is returned as a percentage.

## Training the Model (Optional)

The trained model is already expected to be present in the `models` folder when running the API. If you want to train the model again, run:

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

Training requires an internet connection the first time the MNIST dataset needs to be downloaded.

## Requirements

Dependencies are listed in `requirements.txt`:

- tensorflow
- keras
- numpy
- opencv-python
- fastapi
- uvicorn
- python-multipart

Install them with:

```bash
pip install -r requirements.txt
```

## Notes

- The model file must be available at `models/mnist_model.keras` before starting the API.
- The `/predict` endpoint expects an uploaded image under the form field name `file`.
- The API resizes uploaded images to `28 × 28`; it does not perform additional digit cropping or centering.
- The confidence value is the selected class probability expressed as a percentage. It should not be interpreted as a guarantee that a prediction is correct.
- The `venv` directory is a local virtual environment and generally should not be committed to Git.

## Future Improvements

- Add input validation for unsupported or unreadable image files.
- Improve preprocessing for images with different backgrounds, digit sizes, and orientations.
- Add automated API tests.
- Deploy the API so it can be accessed outside the local machine.
- Build a frontend for drawing or uploading handwritten digits.

---

**Built with Python, CNN, TensorFlow/Keras, and FastAPI.**
