import sys
import os

# Try to import emoji
try:
    import emoji
    print(f"SUCCESS: emoji module imported. Version: {emoji.__version__}")
except ImportError as e:
    print(f"FAILURE: {e}")
    sys.exit(1)

# Try to import Preprocessor to ensure everything is fine
try:
    from src.data.preprocessor import Preprocessor
    p = Preprocessor()
    test_text = "I love this! 😊"
    cleaned = p.preprocess(test_text)
    # Use ascii representation for printing to avoid console encoding issues
    print(f"SUCCESS: Preprocessor test: '{test_text.encode('ascii', 'ignore').decode()}' -> '{cleaned}'")
    if "EMOJI_POS" in cleaned:
        print("SUCCESS: Emoji was correctly mapped to EMOJI_POS")
    else:
        print("FAILURE: Emoji was NOT mapped to EMOJI_POS")
except Exception as e:
    print(f"FAILURE: Preprocessor failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
