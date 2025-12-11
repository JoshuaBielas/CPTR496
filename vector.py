import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urljoin
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import numpy as np
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
import os

# I worked with ChatGPT and Copilot to write this code.

# ----------------------------
# Step 1: Parse courses from markdown file
# ----------------------------
print("Reading courses from courses.md...")

with open("courses.md", "r") as f:
    content = f.read()

# Split by course headers (## CPTR XXX - COURSE NAME)
course_pattern = r"## (CPTR \d+) - ([^\n]+)\n\n((?:(?!## CPTR).)*?)(?=##|$)"
matches = re.findall(course_pattern, content, re.DOTALL)

course_data = []
for course_code, course_title, description in matches:
    # Clean up description
    description = description.strip()
    
    # Extract prerequisite
    prereq_match = re.search(r'\*\*Prerequisite[s]?:\*\*\s*(.+?)(?:\n|$)', description)
    prerequisite = prereq_match.group(1).strip() if prereq_match else None
    
    # Remove prerequisite lines from description
    description = re.sub(r'\*\*Prerequisite.*?\*\*', '', description, flags=re.DOTALL)
    description = re.sub(r'\n+', ' ', description).strip()
    
    course_data.append({
        'code': course_code.strip(),
        'title': course_title.strip(),
        'description': description,  # Store first 500 chars
        'prerequisite': prerequisite
    })

# ----------------------------
# Step 2: Preprocess text for Word2Vec
# ----------------------------
course_texts = []
for course in course_data:
    # Combine code, title, and description for embedding
    full_text = f"{course['code']} {course['title']} {course['description']}"
    course_texts.append(full_text)

tokenized_texts = [simple_preprocess(text) for text in course_texts]

# ----------------------------
# Step 3: Train Word2Vec model
# ----------------------------
model = Word2Vec(sentences=tokenized_texts, vector_size=100, window=5, min_count=1, workers=4)
print("Word2Vec model trained.")

# ----------------------------
# Step 4: Create page embeddings
# ----------------------------
def get_page_vector(tokens, model):
    vectors = []
    for token in tokens:
        if token in model.wv:
            vectors.append(model.wv[token])
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

page_embeddings = {}
for course, tokens in zip(course_data, tokenized_texts):
    course_key = course['code']
    page_embeddings[course_key] = get_page_vector(tokens, model)


# Save embeddings for later use
# Connect to local MongoDB
MONGODB_URI = "mongodb://localhost:27017"

client = MongoClient(MONGODB_URI)

# Test the connection
try:
    client.admin.command('ping')
    print("Successfully connected to MongoDB!")
except Exception as e:
    print(f"Failed to connect to MongoDB: {e}")
    raise

# Access the database and collection
db = client["course_embeddings"]
collection = db["embeddings"]

# Clear existing embeddings before writing new ones
collection.delete_many({})
print("Cleared existing embeddings from database.")

# Convert embeddings to a format suitable for MongoDB
documents = []
for course in course_data:
    course_key = course['code']
    if course_key in page_embeddings:
        embedding = page_embeddings[course_key]
        
        doc = {
            "course_code": course['code'],
            "course_name": course['title'],
            "description": course['description'],
            "prerequisite": course['prerequisite'],
            "embedding": embedding.tolist(),  # Convert numpy array to list for JSON serialization
            "vector_size": int(embedding.shape[0])
        }
        documents.append(doc)

# Insert documents into MongoDB
if documents:
    result = collection.insert_many(documents)
    print(f"Successfully saved {len(result.inserted_ids)} course embeddings to MongoDB")
else:
    print("No documents to save")

# Save the Word2Vec model for use in search
model.save("word2vec_model.bin")
print("Word2Vec model saved as word2vec_model.bin")

# Close the connection
client.close()
print("MongoDB connection closed.")