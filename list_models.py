"""Print the model IDs available on your AMD Token Lab endpoint. Run before first use."""
from classifier import get_client

if __name__ == "__main__":
    for model in get_client().models.list().data:
        print(model.id)
