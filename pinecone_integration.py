print('=== pinecone_integration.py script started ===')
import os
import json
import pinecone
import pandas as pd
from sentence_transformers import SentenceTransformer
import logging
from dotenv import load_dotenv
import numpy as np
from tqdm import tqdm
import pickle
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pinecone configuration
index_name = "product-recommendations"
EMBEDDINGS_DIR = "embeddings"
EMBEDDINGS_FILE = "product_embeddings_aggregated.pkl"
PROGRESS_FILE = os.path.join(EMBEDDINGS_DIR, "upload_progress.json")
BATCH_SIZE = 500  # Larger batches = fewer API calls (Pinecone supports up to 1000)
MAX_UPLOAD_WORKERS = 4  # Parallel batch uploads
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 output dimension (do not use 768)

def save_embeddings(embeddings, metadata):
    """Save embeddings and metadata to disk."""
    Path(EMBEDDINGS_DIR).mkdir(exist_ok=True)
    save_path = os.path.join(EMBEDDINGS_DIR, EMBEDDINGS_FILE)
    with open(save_path, 'wb') as f:
        pickle.dump({
            'embeddings': embeddings,
            'metadata': metadata
        }, f)
    logger.info(f"Saved embeddings to {save_path}")

def load_embeddings():
    """Load embeddings and metadata from disk."""
    save_path = os.path.join(EMBEDDINGS_DIR, EMBEDDINGS_FILE)
    if os.path.exists(save_path):
        with open(save_path, 'rb') as f:
            data = pickle.load(f)
        logger.info(f"Loaded embeddings from {save_path}")
        return data['embeddings'], data['metadata']
    return None, None

def load_upload_progress():
    """Load resume state. Returns None if no progress or invalid."""
    if not os.path.exists(PROGRESS_FILE):
        return None
    try:
        with open(PROGRESS_FILE) as f:
            p = json.load(f)
        return p
    except Exception:
        return None

def save_upload_progress(last_completed_batch_index, total_vectors, batch_size):
    """Save progress so upload can be resumed later."""
    Path(EMBEDDINGS_DIR).mkdir(exist_ok=True)
    with open(PROGRESS_FILE, 'w') as f:
        json.dump({
            "last_completed_batch_index": last_completed_batch_index,
            "total_vectors": total_vectors,
            "batch_size": batch_size,
        }, f, indent=2)

def clear_upload_progress():
    """Remove progress file after successful completion."""
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)
        logger.info("Cleared upload progress file.")

def main():
    """Main execution function."""
    try:
        print("\n=== Starting Pinecone Integration ===")
        
        # Initialize Pinecone
        print("Initializing Pinecone...")
        pc = pinecone.Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        
        # Get or create index (dimension must match embedding model: all-MiniLM-L6-v2 -> 384)
        print("Getting or creating index...")
        try:
            pc.create_index(
                name=index_name,
                spec=pinecone.ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                ),
                dimension=EMBEDDING_DIM,
                metric='cosine'
            )
            print("Index created successfully!")
        except Exception as e:
            if "ALREADY_EXISTS" in str(e):
                index_info = pc.describe_index(index_name)
                current_dim = getattr(index_info, 'dimension', None)
                if current_dim is None and isinstance(index_info, dict):
                    current_dim = index_info.get('dimension')
                if current_dim is not None and current_dim != EMBEDDING_DIM:
                    print(f"Index exists with dimension {current_dim}; model uses {EMBEDDING_DIM}. Recreating index...")
                    pc.delete_index(index_name)
                    pc.create_index(
                        name=index_name,
                        spec=pinecone.ServerlessSpec(cloud="aws", region="us-east-1"),
                        dimension=EMBEDDING_DIM,
                        metric='cosine'
                    )
                    print("Index recreated with correct dimension.")
                else:
                    print(f"Index '{index_name}' already exists. Connecting...")
            else:
                raise e

        # Connect to the index
        index = pc.Index(index_name)
        
        # Check if index already has vectors
        stats = index.describe_index_stats()
        print(f"\nCurrent index statistics: {stats}")
        choice = None  # 1=keep, 2=delete and re-upload, 3=resume

        # Load data and aggregate to one row per product (StockCode)
        print("\nLoading data...")
        df = pd.read_csv('data/cleaned_products.csv')
        df = df.dropna(subset=['UnitPrice'])
        print(f"Loaded {len(df):,} rows (transaction-level)")

        # One row per StockCode: prefer non-empty description, then first occurrence
        df = df.copy()
        df['Description'] = df['Description'].fillna('')
        df['_len'] = df['Description'].str.len()
        df_agg = (
            df.sort_values('_len', ascending=False)
            .drop_duplicates(subset=['StockCode'], keep='first')
            [['StockCode', 'Description', 'UnitPrice', 'Country']]
        )
        df_agg['Country'] = df_agg['Country'].fillna('').astype(str)
        print(f"Aggregated to {len(df_agg):,} unique products (one vector per product)\n")

        if stats.total_vector_count > 0:
            print(f"Index already contains {stats.total_vector_count} vectors.")
            progress = load_upload_progress()
            if progress is not None:
                print("Resume file found (previous upload was interrupted).")
            print("Would you like to:")
            print("1. Keep existing vectors and exit")
            print("2. Delete all vectors and re-upload from start")
            if progress is not None:
                print("3. Resume upload from where you left off")
            choice = input("Enter your choice (1, 2, or 3): ").strip()

            if choice == "1":
                print("Exiting without changes.")
                return
            elif choice == "2":
                print("Deleting all vectors...")
                index.delete(delete_all=True)
                clear_upload_progress()
                print("All vectors deleted.")
            elif choice == "3" and progress is not None:
                print("Will resume after building vector list.")
            else:
                if choice == "3":
                    print("No resume data found. Starting from beginning.")
                else:
                    print("Invalid choice. Exiting.")
                    return

        # Check for existing embeddings (for aggregated data)
        embeddings, metadata = load_embeddings()
        if embeddings is not None and len(metadata['stock_codes']) != len(df_agg):
            print(f"Existing embeddings count ({len(metadata['stock_codes'])}) does not match aggregated products ({len(df_agg)}). Recreating embeddings.")
            embeddings, metadata = None, None
        if embeddings is None:
            print("Creating embeddings...")
            model = SentenceTransformer('all-MiniLM-L6-v2')
            descriptions = df_agg['Description'].fillna('').tolist()
            embeddings = model.encode(descriptions, show_progress_bar=True)
            embeddings = np.array(embeddings)
            metadata = {
                'stock_codes': df_agg['StockCode'].tolist(),
                'descriptions': df_agg['Description'].tolist(),
                'prices': df_agg['UnitPrice'].tolist(),
                'categories': df_agg['Country'].tolist()
            }
            save_embeddings(embeddings, metadata)
            print(f"Created {len(embeddings):,} embeddings")
        else:
            print("Using pre-computed embeddings from disk")

        # Build full vector list
        vectors = []
        for i, (stock_code, desc, price, category) in enumerate(zip(
            metadata['stock_codes'],
            metadata['descriptions'],
            metadata['prices'],
            metadata['categories']
        )):
            vectors.append({
                'id': str(stock_code),
                'values': embeddings[i].tolist(),
                'metadata': {
                    'name': str(desc) if desc else '',
                    'description': str(desc) if desc else '',
                    'price': float(price),
                    'category': str(category) if category else ''
                }
            })

        total_vectors = len(vectors)
        total_batches = (total_vectors + BATCH_SIZE - 1) // BATCH_SIZE
        progress = load_upload_progress()
        start_batch_index = 0

        if progress is not None and stats.total_vector_count > 0 and choice == "3":
            if progress.get('total_vectors') == total_vectors and progress.get('batch_size') == BATCH_SIZE:
                start_batch_index = progress['last_completed_batch_index'] + 1
                print(f"\nResuming from batch {start_batch_index + 1}/{total_batches} ({start_batch_index * BATCH_SIZE} vectors already uploaded)")
            else:
                print("Progress file does not match current run (different vector count or batch size). Starting from beginning.")
                clear_upload_progress()

        # Upload batches (with optional parallel workers)
        print(f"\nUploading {total_vectors:,} vectors in {total_batches} batches (batch size {BATCH_SIZE})...")
        batch_indices = range(start_batch_index, total_batches)

        def upload_batch(batch_i):
            start = batch_i * BATCH_SIZE
            end = min(start + BATCH_SIZE, total_vectors)
            batch = vectors[start:end]
            index.upsert(vectors=batch)
            return batch_i

        try:
            if MAX_UPLOAD_WORKERS <= 1:
                for batch_i in tqdm(batch_indices, desc="Uploading"):
                    upload_batch(batch_i)
                    save_upload_progress(batch_i, total_vectors, BATCH_SIZE)
            else:
                with ThreadPoolExecutor(max_workers=MAX_UPLOAD_WORKERS) as executor:
                    futures = {executor.submit(upload_batch, batch_i): batch_i for batch_i in batch_indices}
                    for fut in tqdm(as_completed(futures), total=len(futures), desc="Uploading"):
                        batch_i = fut.result()
                        save_upload_progress(batch_i, total_vectors, BATCH_SIZE)
        except Exception as e:
            logger.error(f"Upload error: {e}. Progress saved; run again and choose '3. Resume' to continue.")
            raise

        clear_upload_progress()
        print("\nVerifying upload...")
        stats = index.describe_index_stats()
        print(f"Final index statistics: {stats}")
        sample_ids = metadata['stock_codes'][:3]
        print(f"\nSample vectors for IDs {sample_ids}: {index.fetch(ids=[str(s) for s in sample_ids])}")
        print("\n=== Process Complete ===\n")
        
    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main() 