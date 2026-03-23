import tiktoken

def count_tokens(text: str, model: str = "gpt-4o-mini"):
    """
    Returns the number of tokens in a string for a given model.
    """
    enc = tiktoken.encoding_for_model(model)
    tokens = enc.encode(text)
    return len(tokens)

if __name__ == "__main__":
    text = """
    This is an example string that we want to count tokens for.
    """

    n = count_tokens(text)
    print(f"Token count: {n}")