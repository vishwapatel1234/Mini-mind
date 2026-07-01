from src.text_normalizer import TextCleaner

def test_cleaner():
    # Simulated messy document extraction
    messy_text = """
    AI Notes — Page 1

    1
    
    Artificial Intelligence (AI) is a broad field of computer science
focused on creating systems that can perform tasks that typically require human
    intelligence. These tasks include reasoning, learning, and decision-
making. 

    Page 2

    2
    
    Over the past decade, AI has rapidly advanced due to improvements in
computational power, availability of large datasets, and breakthroughs in deep learning.
    
    
    
    “Embèddings” are extremly senstives to noise.
    
    * They standardizes  unicode forms.
    * Converts    special characters.    
    
    102
    
    Page 3 
    
    """
    
    print("--- RAW MESSY TEXT ---")
    print(repr(messy_text))
    
    print("\n--- CLEANED TEXT ---")
    cleaned = TextCleaner.normalize(messy_text)
    print(repr(cleaned))
    print("\n")
    print(cleaned)

if __name__ == "__main__":
    test_cleaner()
