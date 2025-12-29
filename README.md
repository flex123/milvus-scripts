# Milvus Scripts

Collection of Python scripts for working with Milvus vector database, specifically for property search with hybrid text and image embeddings.

## Scripts

### create_native_hybrid_collection.py

Interactive script to create a new Milvus collection using native hybrid search (Milvus 2.6.7+).

**Features:**
- Creates collections with separate text and image vector fields
- Uses HNSW index for text embeddings (512 dimensions)
- Uses IVF_FLAT index for image embeddings (512 dimensions)
- Supports hybrid search with RRFRanker and WeightedReranker
- Optionally loads sample property data with embeddings

**Usage:**
```bash
python create_native_hybrid_collection.py
```

**Requirements:**
- pymilvus
- sentence-transformers (for loading data with embeddings)
- pandas (for CSV loading)

**Collection Schema:**
- **id**: INT64 (primary key)
- **text_embedding**: FLOAT_VECTOR (512 dim) - for text search
- **image_embedding**: FLOAT_VECTOR (512 dim) - for image similarity
- **title, description, price, city, state**: Property metadata
- **bedrooms, bathrooms, square_feet**: Property specifications
- **property_type**: VARCHAR
- **has_pool, has_garden, has_ocean_view, has_mountain_view**: BOOL
- **neighborhood, address, zip_code**: Location details
- **image_url**: VARCHAR
- **year_built**: INT64

## Sample Data

### properties_data.csv

Sample real estate property data with the following fields:
- Property ID, title, description
- Price, location (city, state, address, zip)
- Specifications (bedrooms, bathrooms, square footage)
- Property type and amenities
- Image URLs for visual search

## Hybrid Search Example

After creating a collection, you can perform hybrid searches:

```python
from pymilvus import AnnSearchRequest, RRFReranker

# Create search requests
req1 = AnnSearchRequest(
    data=[text_vector],
    anns_field="text_embedding",
    param={"metric_type": "IP", "params": {"ef": 64}},
    limit=10
)

req2 = AnnSearchRequest(
    data=[image_vector],
    anns_field="image_embedding",
    param={"metric_type": "IP", "params": {"nprobe": 16}},
    limit=10
)

# Hybrid search with balanced fusion
rerank = RRFReranker(weights=[0.7, 0.3])
results = collection.hybrid_search([req1, req2], rerank=rerank, limit=10)
```

## Requirements

Install dependencies:
```bash
pip install pymilvus sentence-transformers pandas pillow requests numpy
```

## Milvus Connection

The scripts require:
- **Host** (required): Your Milvus server hostname
- **Port** (default: 443): Milvus server port
- **Secure connection**: Enabled by default

## License

MIT
