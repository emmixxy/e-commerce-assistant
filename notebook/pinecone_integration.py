# Import necessary libraries
import pinecone
from sentence_transformers import SentenceTransformer
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv('../data/cleaned_dataset.csv')
print(df.head())

# Initialize Pinecone client
api_key = 'YOUR_PINECONE_API_KEY'  # Replace with your actual API key
environment = 'YOUR_PINECONE_ENVIRONMENT'  # Replace with your actual environment
pinecone.init(api_key=api_key, environment=environment)

# Create or connect to an existing index
index_name = 'product-vectors'
if index_name not in pinecone.list_indexes():
    pinecone.create_index(name=index_name, dimension=768)  # 768 is the default dimension for Sentence Transformers
index = pinecone.Index(index_name)

# Load the Sentence Transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings for product descriptions
descriptions = df['description'].tolist()  # Assuming 'description' is the column for product descriptions
embeddings = model.encode(descriptions)
print(f'Generated {len(embeddings)} embeddings.')

# Prepare vectors for upload
vectors = []
for i, (product_id, embedding) in enumerate(zip(df['product_id'], embeddings)):  # Assuming 'product_id' is the column for product IDs
    vectors.append({
        'id': str(product_id),
        'values': embedding.tolist(),
        'metadata': {
            'name': df.iloc[i]['name'],  # Assuming 'name' is the column for product names
            'description': df.iloc[i]['description']
        }
    })

# Upload vectors to Pinecone
index.upsert(vectors=vectors)
print('Vectors uploaded to Pinecone successfully!') 