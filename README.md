# GCP Face Recognition POC

This is a Node.js Proof of Concept (POC) for detecting and grouping faces in images using Google Cloud Platform (GCP) services. 

The project pipeline works as follows:
1. **Face Detection**: Uses the Google Cloud Vision API to detect faces within an image and get their bounding boxes.
2. **Face Cropping**: Uses the `canvas` library to crop the detected faces from the original image based on the bounding boxes.
3. **Face Embedding**: Sends the cropped face image to Google Cloud Vertex AI (`multimodalembedding@001` model) to generate an image embedding (a vector representation of the face).
4. **Similarity Matching**: Stores the embeddings in an in-memory database and uses Cosine Similarity to compare new face embeddings against existing ones. If the similarity score is above a threshold (0.85), it groups them under the same `faceId`.

## Prerequisites

- Node.js (v14 or higher recommended)
- A Google Cloud Platform (GCP) project with the following APIs enabled:
  - Cloud Vision API
  - Vertex AI API
- A GCP Service Account with permissions to access Vision API and Vertex AI.

## Getting Started

Follow these steps to run the project locally after cloning the repository.

### 1. Clone the repository

```bash
git clone <repository-url>
cd gcp-face-poc
```

### 2. Install dependencies

Run the following command to install all required npm packages:

```bash
npm install
```

### 3. Set up GCP Credentials

You need to provide GCP credentials for the APIs to work. 

1. Create a service account in your GCP console and generate a JSON key file.
2. Place the generated JSON key file in the root directory of this project.
3. Name the file `service-account-key.json`.

*Note: Make sure your `service-account-key.json` is added to your `.gitignore` file to prevent committing sensitive credentials.*

### 4. Configure Environment Variables

Create a `.env` file in the root of the project with the following content, pointing to your service account key file:

```env
GOOGLE_APPLICATION_CREDENTIALS=./service-account-key.json
```

### 5. Update Project Configuration (Optional)

In `faceTest.js`, ensure the project settings match your GCP project:

```javascript
const PROJECT = 'maps-development-341406'; // Replace with your GCP Project ID
const LOCATION = 'us-central1';            // GCP Region where the model is hosted
const MODEL_ID = 'multimodalembedding@001';
```

### 6. Add Images for Testing

Create an `images` folder in the root directory (if it doesn't exist) and add some sample images to it. The current demo code looks for:
- `./images/deepika1.jpg`
- `./images/deepika2.jpg`
- `./images/yash1.jpg`

You can modify these paths at the bottom of the `faceTest.js` file inside the demo execution block.

### 7. Run the Application

Execute the start script to run the POC:

```bash
npm start
```
*Alternatively, you can run: `node faceTest.js`*

## Output

The application will print logs to the console as it detects faces, generates embeddings, compares them with the database using cosine similarity, and assigns them `faceId`s. At the end of the demo, it lists all grouped images for a particular face.
