# AI-Generated Image Classification Using CNNs

## Project Overview

As AI-generated images become more realistic, it becomes harder to tell them apart from authentic images. In January 2026, fake images of Nicolás Maduro in custody with DEA agents spread across social media. The images reached millions of viewers before fact-checkers exposed them as AI-generated.

This project adds to efforts to identify AI-generated images by using Convolutional Neural Networks (CNNs) to classify images as either **AI-generated (FAKE)** or **real (REAL)**.


## Dataset

This project uses the [CIFAKE dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images), downloaded from Kaggle. 

The real images originate from CIFAR-10 by Krizhevsky and Hinton (2009). The AI-generated images are from the CIFAKE research by Bird and Lotfi (2024).

The dataset contains 120,000 RGB images, each 32 × 32 pixels in size.

- **FAKE:** 60,000 AI-generated images
- **REAL:** 60,000 real images

The dataset was divided into three sets:

- **Training:** 80,000 images
- **Validation:** 20,000 images
- **Testing:** 20,000 images


## Exploratory Data Analysis (EDA)

Exploratory data analysis was performed to understand the dataset before model training.

The analysis included:

- **Class Distribution:** Checked the number of FAKE and REAL images to confirm the dataset was balanced.
- **Image Inspection:** Viewed sample images from both classes to compare their visual characteristics.
- **Image Properties:** Examined image dimensions, color modes, and pixel values.
- **Pixel Intensity Analysis:** Compared average pixel intensity between FAKE and REAL images. FAKE images had an average intensity of 107.88, while REAL images had an average intensity of 118.05.
- **Pixel Value Range:** Confirmed that both classes contained pixel values ranging from 0 to 255.
- **Feature Importance Analysis:** Used Grad-CAM to visualize image regions that influenced the model's REAL and FAKE predictions.

See [Section 3: Exploratory Data Analysis](NOTEBOOK_LINK) for more details.

## Model Training and Evaluation

Three CNN architectures were developed and evaluated:

- **BaselineCNN:** Established a baseline for image classification.
- **DeeperCNN:** Added network depth to explore whether additional layers improved performance.
- **TunedCNN:** Used a modified architecture and hyperparameter settings to improve classification performance.

Each model was trained for five epochs and evaluated using the validation set. The best-performing model was then evaluated on the test set.

### Hyperparameter Tuning

The TunedCNN model was tested with a dropout rate of 0.5 and a learning rate of 0.0005. The results were compared with the original settings to evaluate their effect on model performance.

### Model Evaluation

The final TunedCNN model was evaluated using the following metrics:

| Metric | Test Score |
|---|---:|
| Accuracy | 93.83% |
| Precision | 94.16% |
| Recall | 93.45% |
| F1 Score | 93.80% |
| ROC-AUC | 98.51% |

## Project Structure

ai-image-classifier/
├── data/
│   ├── train/
│   └── test/
├── docs/
│   └── project_architecture_light.png
├── models/
│   └── model.pth
├── notebooks/
│   └── image_classifier.ipynb
├── sample_images/
│   ├── sample_fake.jpg
│   └── sample_real.jpg
├── src/
├── .dockerignore
├── .gitignore
├── .python-version
├── Dockerfile
├── predict.py
├── pyproject.toml
├── README.md
├── serve.py
├── train.py
└── uv.lock

## Project Architecture

![Project Architecture](docs/project_architecture_light.png)


## Environment Setup

### Clone the repo

```bash
git clone https://github.com/mnygit/ai-image-classifier.git
cd ai-image-classifier
```

### Install uv

If uv is not already installed, use the command for your operating system below.

**macOS (Homebrew)**

```bash
brew install uv
```

**Windows (WinGet)**

```powershell
winget install --id=astral-sh.uv -e
```

**Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify the installation:

```bash
uv --version
```

Install project dependencies

```bash
uv sync
```

## Reproduce Model Training

Follow these steps to train the model.

**Step 1. Download the training data**
Download the [CIFAKE dataset from Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) as a zip file.

**Step 2. Add training data to project data folder**
Unzip the downloaded dataset. Only copy the `train` folder into this project's `data` folder. The structure should look like this:

data/
├── .gitkeep
└── train/
    ├── FAKE/
    └── REAL/ 

**Step 3. Run the train.py file**
Open terminal in the project and run:

   ```bash
   uv run python train.py
   ```

Wait for training to finish. The training and validation losses appear in the terminal. The trained model is saved to `models/model.pth`. 

**Step 4. Test model with the REAL and FAKE sample images**

Run `predict.py` with the REAL sample image:

   ```bash
   uv run python predict.py sample_images/sample_real.jpg
   ```

Run `predict.py` with the FAKE sample image:

   ```bash
   uv run python predict.py sample_images/sample_fake.jpg
   ```

Each command displays the model's prediction (REAL or FAKE) and its confidence score.
       
## Model Deployment and API

The trained CNN model is served through FastAPI and has two endpoints:

- **GET /health:** Checks whether the API is running.
- **POST /predict:** Accepts an image and returns the predicted class (REAL or FAKE) with a confidence score.

The API also provides documentation through Swagger UI.

### Running the project locally

Start the FastAPI application

```bash
uv run uvicorn serve:app --reload
```

Open the API documentation

Open [http://localhost:8000/docs](http://localhost:8000/docs) in a browser.

**Test the health endpoint**

1. Expand the `GET /health` endpoint.
2. Select **Try it out**.
3. Select **Execute**.
4. Confirm that the response shows `{"status": "ok"}`.

**Test image predictions**

1. Expand the `POST /predict` endpoint.
2. Select **Try it out**.
3. In this project, locate the `sample_images/` folder. You will need to upload one of the two sample images at a time to test:
   - `sample_fake.jpg`
   - `sample_real.jpg`
4. Select **Execute** to submit the image.
5. Review the prediction and confidence score in the response.
6. To test the second image, select **Clear**, upload the image and select **Execute**. The previous image may still appear in the file field, but selecting the new image replaces it.

## Run with Docker

### Build the Docker image

```bash
docker build -t ai-image-classifier .
```

### Run the Docker container

```bash
docker run -p 8000:8000 --name ai-image-classifier ai-image-classifier
```

**Test the API**

1. Open [http://localhost:8000/docs](http://localhost:8000/docs) in a browser.
2. Expand `GET /health`, select **Try it out**, then **Execute**. Confirm the response shows `{"status": "ok"}`.
3. Expand `POST /predict` and select **Try it out**.
4. Upload one of the sample images from the `sample_images/` folder.
   - `sample_fake.jpg`
   - `sample_real.jpg`
5. Select **Execute** and review the prediction and confidence score.
6. Repeat with the second sample image.

**To stop and remove the container after testing, run:**

```bash
docker stop ai-image-classifier

docker rm ai-image-classifier
```

## Limitations

The model was trained on 32 × 32 pixel images from the CIFAKE dataset. Its performance on images from other datasets or newer AI image generators has not been tested.

Future work could explore higher-resolution images and newer AI-generated images. This could improve the model's ability to classify a wider range of content.

## References

Bird, J. J., & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. *IEEE Access, 12*, 15642–15650. https://doi.org/10.1109/ACCESS.2024.3356122

Krizhevsky, A., & Hinton, G. (2009). *Learning multiple layers of features from tiny images.* University of Toronto. https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf