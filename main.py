import openai

openai.api_key = "your_api_key"

response = openai.Embedding.create(
    input="cat",
    model="text-embedding-3-small"
)

embedding = response['data'][0]['embedding']
print(embedding[:10])  # just show first 10 values
