import numpy as np
from pymongo.mongo_client import MongoClient
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import os

# I worked with copilot to write this code.

# Connect to local MongoDB
MONGODB_URI = "mongodb://localhost:27017"
client = MongoClient(MONGODB_URI)

db = client["course_embeddings"]
collection = db["embeddings"]

# Load the Word2Vec model
MODEL_PATH = "word2vec_model.bin"
if not os.path.exists(MODEL_PATH):
    print(f"Error: {MODEL_PATH} not found. Please run database_saving.py first.")
    exit(1)

model = Word2Vec.load(MODEL_PATH)
print(f"Loaded Word2Vec model with vector size: {model.vector_size}")

def get_search_vector(search_term, model):
    """Convert a search term into a vector using the Word2Vec model."""
    tokens = simple_preprocess(search_term)
    vectors = []
    
    for token in tokens:
        if token in model.wv:
            vectors.append(model.wv[token])
    
    if len(vectors) == 0:
        # If no tokens found, return zero vector
        return np.zeros(model.vector_size)
    
    # Average the token vectors
    return np.mean(vectors, axis=0)

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    if not vec1.any() or not vec2.any():
        return 0.0
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

def search_embeddings(search_term, top_k=5):
    """
    Search the database for courses similar to the search term.
    
    Args:
        search_term (str): The term to search for
        top_k (int): Number of top results to return
    
    Returns:
        list: Top matching courses with similarity scores
    """
    
    # Get the search vector
    search_vector = get_search_vector(search_term, model)
    
    if not search_vector.any():
        print(f"Warning: No tokens found for '{search_term}'. Showing all courses.")
        all_docs = list(collection.find())
        return [{'course_code': doc.get('course_code', 'Unknown'), 'course_name': doc.get('course_name', 'Unknown'), 'description': doc.get('description', ''), 'similarity': 0} for doc in all_docs[:top_k]]
    
    # Fetch all embeddings from the database
    all_docs = list(collection.find())
    
    if not all_docs:
        print("No embeddings found in database. Run database_saving.py first.")
        return []
    
    results = []
    for doc in all_docs:
        course_embedding = np.array(doc['embedding'])
        
        # Calculate cosine similarity
        similarity = cosine_similarity(search_vector, course_embedding)
        
        # Boost similarity if search term matches course code (exact or partial)
        if search_term.upper() in doc.get('course_code', '').upper():
            similarity = max(similarity, 0.95)  # Give high boost for code match
        
        results.append({
            'course_code': doc.get('course_code', 'Unknown'),
            'course_name': doc.get('course_name', 'Unknown'),
            'description': doc.get('description', 'No description available'),
            'similarity': similarity
        })
    
    # Sort by similarity and return top_k
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return results[:top_k]

def search_by_keyword(keyword, top_k=5):
    """
    Search for courses by keyword in course code or name.
    
    Args:
        keyword (str): Keyword to search for
        top_k (int): Number of results to return
    
    Returns:
        list: Matching courses
    """
    
    results = []
    all_docs = list(collection.find())
    
    for doc in all_docs:
        if keyword.lower() in doc['course_code'].lower() or keyword.lower() in doc['course_name'].lower():
            results.append({
                'course_code': doc['course_code'],
                'course_name': doc['course_name'],
                'prerequisite': doc.get('prerequisite', 'None'),
                'description': doc.get('description', '')
            })
    
    return results[:top_k]

def get_course_prerequisites(course_code):
    """
    Get prerequisites for a specific course.
    
    Args:
        course_code (str): Course code (e.g., "CPTR 141")
    
    Returns:
        dict: Course info with prerequisites, or None if not found
    """
    
    doc = collection.find_one({"course_code": course_code})
    
    if not doc:
        return None
    
    return {
        'course_code': doc['course_code'],
        'course_name': doc['course_name'],
        'prerequisite': doc.get('prerequisite', 'None'),
        'description': doc.get('description', '')
    }

if __name__ == "__main__":
    print("=" * 80)
    print("COURSE EMBEDDINGS SEMANTIC SEARCH".center(80))
    print("=" * 80)
    print()
    
    while True:
        print("\nOptions:")
        print("  1. Semantic search by term (Vector Search)")
        print("  2. Keyword search by course code/name")
        print("  3. Get prerequisites for a course")
        print("  4. Exit")
        print()
        
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == "1":
            search_term = input("Enter search term: ").strip()
            if not search_term:
                print("Search term cannot be empty.")
                continue
            
            print(f"\n{'─' * 80}")
            print(f"SEARCH RESULTS FOR: '{search_term.upper()}'")
            print(f"{'─' * 80}\n")
            
            results = search_embeddings(search_term, top_k=5)
            
            if not results:
                print("  No results found.\n")
            else:
                for i, result in enumerate(results, 1):
                    print(f"  [{i}] {result['course_code']} – {result['course_name']}")
                    print(f"      Similarity Score: {result['similarity']:.2%}")
                    print(f"      Description: {result['description']}")
                    print()
        
        elif choice == "2":
            keyword = input("Enter course code or name to search: ").strip()
            if not keyword:
                print("Keyword cannot be empty.")
                continue
            
            print(f"\n{'─' * 80}")
            print(f"KEYWORD SEARCH RESULTS FOR: '{keyword.upper()}'")
            print(f"{'─' * 80}\n")
            
            results = search_by_keyword(keyword, top_k=10)
            
            if not results:
                print("  No results found.\n")
            else:
                for i, result in enumerate(results, 1):
                    print(f"  [{i}] {result['course_code']} – {result['course_name']}")
                    print(f"      Prerequisite: {result['prerequisite']}")
                    print()
        
        elif choice == "3":
            course_code = input("Enter course code (e.g., CPTR 141): ").strip()
            if not course_code:
                print("Course code cannot be empty.")
                continue
            
            course_info = get_course_prerequisites(course_code)
            
            if course_info:
                print(f"\n{'─' * 80}")
                print(f"  {course_info['course_code']} – {course_info['course_name']}")
                print(f"  Prerequisite: {course_info['prerequisite']}")
                print(f"{'─' * 80}\n")
            else:
                print(f"\nCourse '{course_code}' not found.\n")
        
        elif choice == "4":
            print("\nGoodbye!")
            break
        
        else:
            print("Invalid choice. Please enter 1-4.")
    
    client.close()

