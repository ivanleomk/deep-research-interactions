from google.genai import Client
from rich import print

client = Client()

response = client.interactions.create(
    model="gemini-3-flash-preview",
    input="Tell me a joke",
)

print(response)
