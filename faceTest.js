

//******************************************************************************************** */ offline model

require('dotenv').config();
const fs = require('fs');
const vision = require('@google-cloud/vision');
const { v4: uuidv4 } = require('uuid');
const { PredictionServiceClient } = require('@google-cloud/aiplatform');
const { createCanvas, loadImage } = require('canvas');

// ----------------------- Clients -----------------------
const visionClient = new vision.ImageAnnotatorClient();
const vertexClient = new PredictionServiceClient({
  apiEndpoint: `us-central1-aiplatform.googleapis.com`,
});

// ----------------------- Project config -----------------------
const PROJECT = 'maps-development-341406';
const LOCATION = 'us-central1';
const MODEL_ID = 'multimodalembedding@001';

// ----------------------- Cosine similarity -----------------------
function cosineSimilarity(vecA, vecB) {
  if (!Array.isArray(vecA) || !Array.isArray(vecB) || vecA.length !== vecB.length) {
    throw new Error('Invalid or mismatched embedding vectors');
  }
  const dot = vecA.reduce((sum, a, i) => sum + a * vecB[i], 0);
  const magA = Math.sqrt(vecA.reduce((sum, a) => sum + a * a, 0));
  const magB = Math.sqrt(vecB.reduce((sum, b) => sum + b * b, 0));
  if (magA === 0 || magB === 0) {
    throw new Error('Zero magnitude vector detected');
  }
  return dot / (magA * magB);
}

// ----------------------- Crop face from image -----------------------
async function cropFace(imagePath, face) {
  if (!face.boundingPoly?.vertices?.length) {
    throw new Error('Invalid face bounding box');
  }
  const image = await loadImage(imagePath);
  const width = face.boundingPoly.vertices[2].x - face.boundingPoly.vertices[0].x;
  const height = face.boundingPoly.vertices[2].y - face.boundingPoly.vertices[0].y;
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d');
  ctx.drawImage(
    image,
    face.boundingPoly.vertices[0].x,
    face.boundingPoly.vertices[0].y,
    width,
    height,
    0,
    0,
    width,
    height
  );
  return canvas.toBuffer('image/jpeg').toString('base64');
}

// ----------------------- Detect faces -----------------------
async function detectFaces(imagePath) {
  if (!fs.existsSync(imagePath)) {
    throw new Error(`Image file not found: ${imagePath}`);
  }
  const [result] = await visionClient.faceDetection({
    image: { content: fs.readFileSync(imagePath) },
  });

  const faces = result.faceAnnotations || [];
  console.log(`Detected ${faces.length} face(s) in ${imagePath}`);
  return faces;
}

// ----------------------- Get embedding from Vertex AI -----------------------
async function getFaceEmbedding(imagePath, face) {
  const imageBytes = await cropFace(imagePath, face);

  const request = {
    endpoint: `projects/${PROJECT}/locations/${LOCATION}/publishers/google/models/${MODEL_ID}`,
    instances: [
      {
        image: {
          bytesBase64Encoded: imageBytes,
          mimeType: 'image/jpeg',
        },
      },
    ],
  };

  const [response] = await vertexClient.predict(request);

  if (!response.predictions?.length || !response.predictions[0].imageEmbedding) {
    throw new Error(`Invalid response from Vertex AI for ${imagePath}`);
  }

  return response.predictions[0].imageEmbedding;
}


// ----------------------- In-memory DB -----------------------
const faceDB = [];

// ----------------------- Store face -----------------------
async function storeFace(imagePath) {
  if (faceDB.some(f => f.imagePath === imagePath)) {
    console.log(`Image ${imagePath} already processed`);
    return faceDB.filter(f => f.imagePath === imagePath).map(f => ({ faceId: f.faceId, imagePath }));
  }
  const faces = await detectFaces(imagePath);
  const threshold = 0.85;
  const storedFaces = [];
  for (const face of faces) {
    try {
      const embedding = await getFaceEmbedding(imagePath, face);
      let assignedId = null;
      for (const existing of faceDB) {
        const score = cosineSimilarity(existing.embedding, embedding);
        console.log(`Similarity score for ${imagePath}: ${score}`);
        if (score >= threshold) {
          assignedId = existing.faceId;
          break;
        }
      }
      if (!assignedId) assignedId = uuidv4();
      faceDB.push({ faceId: assignedId, imagePath, embedding });
      storedFaces.push({ faceId: assignedId, imagePath });
      console.log(`Stored face from ${imagePath} as faceId=${assignedId}`);
    } catch (err) {
      console.warn(`Failed to process face in ${imagePath}: ${err.message}`);
    }
  }
  return storedFaces;
}

// ----------------------- Retrieve all images for a faceId -----------------------
function getAllImagesForFaceId(faceId) {
  return faceDB.filter(f => f.faceId === faceId).map(f => f.imagePath);
}

// ----------------------- Demo -----------------------
(async () => {
  try {
    const images = ['./images/deepika1.jpg', './images/deepika2.jpg', './images/yash1.jpg'];
    for (const img of images) {
      if (!fs.existsSync(img)) {
        console.error(`Image not found: ${img}`);
        continue;
      }
      await storeFace(img);
    }
    const newFaces = await storeFace('./images/deepika1.jpg');
    for (const face of newFaces) {
      console.log(`All images for faceId=${face.faceId}:`, getAllImagesForFaceId(face.faceId));
    }
  } catch (err) {
    console.error("Error in demo:", err);
  }
})();

