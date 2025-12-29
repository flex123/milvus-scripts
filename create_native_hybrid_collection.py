#!/usr/bin/env python3
"""
Create new collection using Milvus 2.6.7 native hybrid search
Interactive version - prompts for configuration
"""

from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
import random

# Dimensions
TEXT_DIM = 512  # CLIP text embedding dimension
IMAGE_DIM = 512  # CLIP image embedding dimension (same as text for CLIP)

def get_user_input():
    """Get configuration from user"""
    print("="*70)
    print("🔧 Milvus Native Hybrid Search Collection Setup")
    print("="*70)

    # Get Milvus connection details
    print("\n📡 Milvus Connection:")
    while True:
        host = input("Enter Milvus host (required): ").strip()
        if host:
            break
        print("❌ Host is required. Please enter a valid host.")

    port_str = input("Enter Milvus port (default: 443): ").strip()
    port = int(port_str) if port_str else 443

    secure = True  # Always use secure connection

    # Get collection details
    print("\n📦 Collection Configuration:")
    collection_name = input("Enter collection name (default: properties): ").strip()
    if not collection_name:
        collection_name = "properties"

    return {
        'host': host,
        'port': port,
        'secure': secure,
        'collection_name': collection_name
    }

def connect_to_milvus(config):
    """Connect to Milvus instance"""
    try:
        connections.connect(
            alias="default",
            host=config['host'],
            port=config['port'],
            secure=config['secure'],
            timeout=30
        )
        print(f"✅ Connected to Milvus at {config['host']}:{config['port']}")
        return True
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return False

def create_collection_schema():
    """Create schema for native hybrid search with separate text and image vectors"""

    # Define fields
    fields = [
        # Primary key
        FieldSchema(
            name="id",
            dtype=DataType.INT64,
            is_primary=True,
            auto_id=False
        ),

        # Text embedding field (from sentence-transformers or CLIP)
        FieldSchema(
            name="text_embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=TEXT_DIM
        ),

        # Image embedding field (from CLIP)
        FieldSchema(
            name="image_embedding",
            dtype=DataType.FLOAT_VECTOR,
            dim=IMAGE_DIM
        ),

        # Property metadata (unchanged)
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=2000),
        FieldSchema(name="price", dtype=DataType.DOUBLE),
        FieldSchema(name="city", dtype=DataType.VARCHAR, max_length=100),
        FieldSchema(name="state", dtype=DataType.VARCHAR, max_length=50),
        FieldSchema(name="bedrooms", dtype=DataType.INT64),
        FieldSchema(name="bathrooms", dtype=DataType.DOUBLE),
        FieldSchema(name="square_feet", dtype=DataType.INT64),
        FieldSchema(name="property_type", dtype=DataType.VARCHAR, max_length=50),
        FieldSchema(name="has_pool", dtype=DataType.BOOL),
        FieldSchema(name="has_garden", dtype=DataType.BOOL),
        FieldSchema(name="has_ocean_view", dtype=DataType.BOOL),
        FieldSchema(name="has_mountain_view", dtype=DataType.BOOL),
        FieldSchema(name="neighborhood", dtype=DataType.VARCHAR, max_length=100),
        FieldSchema(name="address", dtype=DataType.VARCHAR, max_length=500),
        FieldSchema(name="zip_code", dtype=DataType.VARCHAR, max_length=10),
        FieldSchema(name="image_url", dtype=DataType.VARCHAR, max_length=1000),
        FieldSchema(name="year_built", dtype=DataType.INT64),
    ]

    # Create schema optimized for hybrid search
    schema = CollectionSchema(
        fields=fields,
        description="Property search with native Milvus 2.6.7 hybrid search",
        enable_dynamic_field=False
    )

    return schema

def create_collection(config):
    """Create and configure the collection with indexes for hybrid search"""

    collection_name = config['collection_name']

    # Check if collection already exists
    if utility.has_collection(collection_name):
        print(f"\n⚠️ Collection '{collection_name}' already exists")
        collection = Collection(collection_name)
        print(f"   Current entities: {collection.num_entities}")

        # Ask if user wants to drop and recreate
        response = input(f"\nDrop and recreate collection '{collection_name}'? (y/N): ").strip().lower()
        if response == 'y':
            utility.drop_collection(collection_name)
            print(f"🗑️ Dropped collection '{collection_name}'")
        else:
            print("   Keeping existing collection")
            return collection

    # Create schema
    schema = create_collection_schema()

    # Create collection
    collection = Collection(
        name=collection_name,
        schema=schema,
        using='default',
        shards_num=2  # Optimized for concurrent searches
    )

    print(f"✅ Created collection '{collection_name}'")

    # Create index for text embedding
    text_index_params = {
        "metric_type": "IP",  # Inner product for CLIP embeddings (better than L2)
        "index_type": "HNSW",  # HNSW for faster search on text embeddings
        "params": {"M": 16, "efConstruction": 256}
    }

    collection.create_index(
        field_name="text_embedding",
        index_params=text_index_params
    )
    print("✅ Created HNSW index on text_embedding field")

    # Create index for image embedding
    image_index_params = {
        "metric_type": "IP",  # Inner product for CLIP embeddings
        "index_type": "IVF_FLAT",  # IVF_FLAT for precise image similarity
        "params": {"nlist": 1024}
    }

    collection.create_index(
        field_name="image_embedding",
        index_params=image_index_params
    )
    print("✅ Created IVF_FLAT index on image_embedding field")

    return collection


def load_sample_data(collection, csv_file="properties_data.csv"):
    """
    Load sample properties from CSV file with embeddings
    """
    print("\n📦 Loading ML models for embedding generation...")
    from sentence_transformers import SentenceTransformer
    import pandas as pd
    import requests
    from PIL import Image
    from io import BytesIO

    text_model = SentenceTransformer('all-MiniLM-L6-v2')
    clip_model = SentenceTransformer('clip-ViT-B-32')
    print("✅ Models loaded successfully")

    # Check if CSV file exists
    try:
        df = pd.read_csv(csv_file)
        print(f"\n📁 Found {csv_file} with {len(df)} properties")
    except FileNotFoundError:
        print(f"\n❌ Error: {csv_file} not found")
        print("   Please ensure the CSV file path is correct")
        return

    print(f"\n📝 Processing {len(df)} properties with embeddings...")

    # Import here to avoid circular import
    import numpy as np

    entities = []

    for i, row in df.iterrows():
        print(f"   Processing {i+1}/{len(df)}: {row['title'][:40]}...")

        # Generate embeddings
        text_for_embedding = f"{row['title']} {row['description']}"
        text_embedding = text_model.encode(text_for_embedding)

        # Ensure 512 dimensions
        if text_embedding.shape[0] > 512:
            text_embedding = text_embedding[:512]
        elif text_embedding.shape[0] < 512:
            text_embedding = np.pad(text_embedding, (0, 512 - text_embedding.shape[0]))
        text_embedding = text_embedding.astype(np.float32)

        # Generate image embedding from the actual image
        try:
            # Download and process the image
            response = requests.get(row['image_url'], timeout=10)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content))
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Use CLIP to encode the actual image
            image_embedding = clip_model.encode(image)
            image_embedding = image_embedding.astype(np.float32)
        except Exception as e:
            print(f"      Warning: Failed to process image {row['image_url']}: {e}")
            # Fallback to text-based embedding
            image_embedding = clip_model.encode([row['title']])[0]
            image_embedding = image_embedding.astype(np.float32)

        # Create entity
        entity = {
            "id": int(row['id']),
            "title": row['title'],
            "description": row['description'],
            "price": float(row['price']),
            "city": row['city'],
            "state": row['state'],
            "bedrooms": int(row['bedrooms']),
            "bathrooms": float(row['bathrooms']),
            "square_feet": int(row['square_feet']),
            "property_type": row['property_type'],
            "has_pool": bool(row['has_pool']),
            "has_garden": bool(row['has_garden']),
            "has_ocean_view": bool(row['has_ocean_view']),
            "has_mountain_view": bool(row['has_mountain_view']),
            "neighborhood": row['neighborhood'],
            "address": row['address'],
            "zip_code": str(row['zip_code']),
            "image_url": row['image_url'],
            "year_built": int(row['year_built']),
            "text_embedding": text_embedding,
            "image_embedding": image_embedding
        }

        entities.append(entity)

        # Insert in batches of 10 for efficiency
        if len(entities) >= 10 or (i == len(df) - 1):
            try:
                batch_size = len(entities) % 10 or 10
                result = collection.insert(entities[-batch_size:])
                print(f"      Inserted batch, IDs: {result.primary_keys[-batch_size:]}")
            except Exception as e:
                print(f"   ❌ Failed to insert batch: {e}")

    # Flush to ensure data is persisted
    try:
        collection.flush()
        print(f"\n✅ Successfully loaded {len(df)} properties from {csv_file}!")

        # Refresh collection stats
        collection.load()
        print(f"📊 Total entities in collection: {collection.num_entities}")

    except Exception as e:
        print(f"\n❌ Failed during data insertion: {e}")
        import traceback
        traceback.print_exc()

def main():

    # Get configuration from user
    config = get_user_input()

    print("\n" + "="*70)
    print("🚀 Creating Native Hybrid Search Collection")
    print(f"📊 Using Milvus v2.6.7 hybrid_search() API")
    print(f"📦 Collection: {config['collection_name']}")
    print(f"📝 Text vector: {TEXT_DIM} dimensions")
    print(f"🖼️ Image vector: {IMAGE_DIM} dimensions")
    print("="*70)

    # Connect to Milvus
    if not connect_to_milvus(config):
        print("\n❌ Failed to connect to Milvus. Please check your connection details and try again.")
        return

    # Create collection
    collection = create_collection(config)

    # Ask if user wants to load sample data
    load_data = input("\nLoad sample data from CSV file? (y/N): ").strip().lower()

    if load_data == 'y':
        # Get CSV file from user
        csv_file = input("Enter CSV file path (default: properties_data.csv): ").strip()
        if not csv_file:
            csv_file = "properties_data.csv"

        # Load sample data with embeddings
        print(f"\n⚠️  Loading ML models and generating embeddings...")
        print(f"   Loading data from: {csv_file}")
        load_sample_data(collection, csv_file)

    # Show collection info
    print("\n" + "="*70)
    print("✅ Collection Setup Completed!")
    print("="*70)

    collection.load()
    print(f"\n📋 Collection Details:")
    print(f"   Name: {collection.name}")
    print(f"   Description: {collection.description}")
    print(f"   Fields: {len(collection.schema.fields)}")
    print(f"   Entities: {collection.num_entities}")

    print("\n🏷️ Vector Fields:")
    for field in collection.schema.fields:
        if field.dtype == DataType.FLOAT_VECTOR:
            print(f"   - {field.name}: {field.dtype} (dim={field.dim})")

    print("\n🔍 Search Capabilities:")
    print("   ✅ Native hybrid_search() with multiple vectors")
    print("   ✅ RRFRanker for balanced fusion")
    print("   ✅ WeightedReranker for custom text/image weights")
    print("   ✅ Independent filtering per vector field")

    print("\n💡 Usage Example:")
    print("""
    from pymilvus import AnnSearchRequest, RRFReranker

    # Create search requests
    req1 = AnnSearchRequest(data=[text_vec], anns_field="text_embedding", ...)
    req2 = AnnSearchRequest(data=[image_vec], anns_field="image_embedding", ...)

    # Hybrid search with 70% text, 30% image
    rerank = RRFReranker(weights=[0.7, 0.3])
    results = collection.hybrid_search([req1, req2], rerank=rerank, limit=10)
    """)

if __name__ == "__main__":
    main()