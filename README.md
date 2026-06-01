# MRM GPT Codes

This repository contains code for a financial regulatory document analysis system using GPT models.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   - Copy `.env.example` to `.env`
   - Add your OpenAI API key to the `.env` file:
     ```
     OPENAI_API_KEY=your_actual_api_key_here
     ```

3. **Run the application:**
   ```bash
   streamlit run streamlit_app.py
   ```

## Security Notes

- **Never commit API keys to version control**
- The `.env` file is already included in `.gitignore`
- All API keys should be stored as environment variables
- If you accidentally commit an API key, immediately rotate it in your OpenAI dashboard

## Files

- `streamlit_app.py` - Main Streamlit application
- `app_utils.py` - Utility functions
- `configs.yaml` - Configuration file
- `dev.ipynb` - Development notebook (outputs cleared for security)
- `llmsherpa.ipynb` - LLM Sherpa processing notebook
- `requirements.txt` - Python dependencies

## Usage

The application provides an interface for querying financial regulatory documents using GPT models. Make sure to set your OpenAI API key in the environment variables before running.
