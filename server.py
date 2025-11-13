import os
import time
from datetime import datetime
import re
import google.generativeai as genai
from flask import Flask, request, jsonify
from flask_cors import CORS # Import CORS
from werkzeug.utils import secure_filename

# --- Logic imported/adapted from recollab.py ---
# Ensure genai is configured (this will be done when recollab is effectively imported by using its functions)
# If recollab.py is not imported directly, this configuration needs to be here.
# For simplicity, assuming recollab.py's top-level genai.configure() is what we rely on.
# If issues arise, we'll explicitly call:
# genai.configure(api_key="YOUR_API_KEY_HERE") # Replace with your actual key or use env vars

MODELS = [
    "gemini-1.5-flash-002",
    "gemini-2.0-flash",
    "gemini-2.5-flash-preview-04-17"
]

def update_progress_server(message):
    """Prints the progress message to the server console."""
    print(f"SERVER LOG: {message}")

def parse_response_server(response_text, custom_prompt):
    try:
        if '## Transcript:' in response_text and '## Summary:' in response_text:
            sections = {}
            current_section = None
            current_content = []
            lines = response_text.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line.startswith('## Transcript:'):
                    current_section = 'transcript'
                    current_content = []
                elif line.startswith('## Summary:'):
                    if current_section:
                        sections[current_section] = '\n'.join(current_content)
                    current_section = 'summary'
                    current_content = []
                elif current_section:
                    current_content.append(line)
            if current_section:
                sections[current_section] = '\n'.join(current_content)
            return sections.get('transcript', ''), sections.get('summary', '')
        else:
            custom_prompt_lower = custom_prompt.lower()
            if any(keyword in custom_prompt_lower for keyword in ['transcript', 'transcribe', 'dialogue']):
                return response_text, ""
            elif any(keyword in custom_prompt_lower for keyword in ['summary', 'summarize', 'brief', 'overview']):
                return "", response_text
            else:
                return response_text, response_text
    except Exception as e:
        update_progress_server(f"Error parsing response: {str(e)}")
        return response_text, f"Error parsing response: {str(e)}"

def summarize_video_core_server(video_file_path, selected_model, user_prompt=""):
    # This function is largely the same as in recollab.py, but uses update_progress_server
    # and parse_response_server.
    # Also, ensure genai is configured if not done globally.
    # genai.configure(api_key="AIzaSyBeKCYPCLqkprxQxDaQWK_OOlbjtKw-BNM") # Ensure this is your key
    
    try:
        update_progress_server(f"Uploading video file: {video_file_path} (Using {selected_model})")
        # The API key is configured when the Flask app starts.
        # No need to check or reconfigure genai.API_KEY here.

        video_file_obj = genai.upload_file(path=video_file_path)
        update_progress_server(f"Upload initiated for {video_file_path}. Waiting for processing...")

        while video_file_obj.state.name == "PROCESSING":
            update_progress_server(f"Processing video {video_file_path} with {selected_model}... Please wait.")
            time.sleep(10)
            video_file_obj = genai.get_file(video_file_obj.name)

        if video_file_obj.state.name == "FAILED":
            update_progress_server(f"File upload failed for {video_file_path}.")
            # It's good practice to delete the failed file from GenAI storage if possible
            # genai.delete_file(video_file_obj.name) 
            raise ValueError(f"File upload failed: {video_file_obj.name}")
        
        update_progress_server(f"Upload completed for {video_file_path}. Video URI: {video_file_obj.uri}")

        if not user_prompt or user_prompt.isspace():
            current_date = datetime.now().strftime("%B %d, %Y")
            prompt_template = f"""Please analyze the video and provide a detailed summary report in the following format:

## Summary:
Meeting/Video Title:
Date: {current_date}
Participants: [List all speakers with their designations]
Key Points:
- Organize points by topic/speaker.
- Include direct quotes when relevant.
Discussion Topics:
[For each major topic discussed]:
- Topic name
- Key points and decisions made
- Relevant speakers
Action Items:
[List action items with]:
- Assigned person
- Due date (if mentioned)
- Priority/status (if mentioned)
Conclusions:
[Summary of final decisions and next steps]
Note: Focus on the content and decisions made.
IMPORTANT: Your response MUST include the "## Summary:" section header exactly as shown above.
CRITICAL: You MUST generate ONLY a summary. Do not generate a transcript."""
            final_prompt = prompt_template
            is_default_prompt = True
        else:
            final_prompt = user_prompt
            is_default_prompt = False

        update_progress_server(f"Generating content using {selected_model} for {video_file_path}...")
        model = genai.GenerativeModel(model_name=selected_model)
        
        response = None
        max_retries = 3
        retry_delay = 15 # seconds
        for attempt in range(max_retries):
            try:
                update_progress_server(f"Attempt {attempt + 1} of {max_retries} to generate content...")
                response = model.generate_content(
                    [video_file_obj, final_prompt],
                    request_options={"timeout": 3600} # Increased timeout to 1 hour
                )
                break # Success, exit loop
            except Exception as e_gen:
                update_progress_server(f"Error during generate_content (attempt {attempt + 1}/{max_retries}): {e_gen}")
                if attempt < max_retries - 1:
                    update_progress_server(f"Retrying in {retry_delay} seconds...")
                    time.sleep(retry_delay)
                else:
                    update_progress_server(f"Max retries reached for generate_content.")
                    raise # Re-raise the last exception if all retries fail
        
        if response is None:
            # This case should ideally be handled by the 'raise' in the loop,
            # but as a safeguard:
            raise Exception("Failed to generate content after multiple retries and no exception was explicitly raised.")

        # Since we only want the summary, we expect the response to be the summary.
        # The parse_response_server might still try to split, or return the whole text as one part.
        # We will prioritize the 'summary' part if available, otherwise assume the whole response is the summary.
        parsed_transcript, parsed_summary = parse_response_server(response.text, final_prompt if not is_default_prompt else "")

        summary = parsed_summary
        if not summary and parsed_transcript: # If summary is empty but transcript has content (e.g. custom prompt asking for transcript)
             # This case should ideally not happen with the default prompt, but for custom prompts,
             # if it asks for something that parse_response_server puts in transcript, we might use it as summary.
             # However, the user's request is to *only* show summary.
             # For now, if the default prompt is used, we expect summary.
             # If a custom prompt is used that *only* generates a transcript, parse_response_server will put it in transcript.
             # The user's request is to remove transcript from output.
             # So, if `is_default_prompt` is true, `parsed_transcript` should be empty.
             # If `is_default_prompt` is false, and `parsed_summary` is empty, we might have an issue.
             # Let's assume for now that if `is_default_prompt` is true, `parsed_summary` will contain the summary.
             # And if `is_default_prompt` is false, the user is responsible for the prompt yielding a summary.
             pass # summary is already parsed_summary

        if is_default_prompt and not summary: # If default prompt was used and summary is still empty
            # This might mean the AI didn't follow "## Summary:" or parse_response_server failed.
            # We'll assume the entire response is the summary in this specific fallback for default prompt.
            summary = response.text
        elif not summary and not parsed_transcript: # If both are empty, use the raw response text as summary
            summary = response.text


        # Fallback logic (simplified as we primarily care about summary)
        # if is_default_prompt and not summary:
        #     # If the AI didn't use "## Summary:", the whole response might be the summary.
        #     # Or parse_response_server might have put it in 'transcript' if it didn't find '## Summary:'
        #     # but found '## Transcript:' (which shouldn't happen with the new prompt).
        #     # For simplicity, if summary is empty after parsing with default prompt, take the whole response.
        #     summary = response.text

        update_progress_server(f"Processing completed for {video_file_path} with {selected_model}!")
        # Clean up the uploaded file from GenAI storage
        try:
            genai.delete_file(video_file_obj.name)
            update_progress_server(f"Successfully deleted temporary file {video_file_obj.name} from GenAI storage.")
        except Exception as e_del:
            update_progress_server(f"Could not delete temporary file {video_file_obj.name} from GenAI storage: {e_del}")
            
        return "", summary # Return empty string for transcript

    except Exception as e:
        update_progress_server(f"Error occurred processing {video_file_path} with {selected_model}: {str(e)}")
        # If video_file_obj exists and has a name, try to delete it
        if 'video_file_obj' in locals() and hasattr(video_file_obj, 'name'):
            try:
                genai.delete_file(video_file_obj.name)
                update_progress_server(f"Cleaned up file {video_file_obj.name} from GenAI storage after error.")
            except Exception as e_del_err:
                update_progress_server(f"Could not delete file {video_file_obj.name} from GenAI storage after error: {e_del_err}")
        return None, f"An error occurred: {str(e)}"

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app) # Enable CORS for all routes by default
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB upload limit

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Ensure the GenAI API key is configured when the app starts.
# Replace "YOUR_API_KEY_HERE" with your actual API key or use environment variables.
# This is critical for the GenAI calls to work.
API_KEY = os.environ.get("GENAI_API_KEY", "AIzaSyBeKCYPCLqkprxQxDaQWK_OOlbjtKw-BNM") # Fallback to the one in recollab
if not API_KEY:
    print("ERROR: GENAI_API_KEY environment variable not set and no fallback key provided.")
    # You might want to exit or raise an error if the API key isn't available
else:
    genai.configure(api_key=API_KEY)
    print("GenAI API Key configured for Flask server.")


@app.route('/summarize', methods=['POST'])
def summarize_endpoint():
    if 'video' not in request.files:
        return jsonify({"error": "No video file part"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No selected video file"}), 400

    selected_model = request.form.get('model', MODELS[0]) # Default to first model
    custom_prompt = request.form.get('prompt', "")

    if selected_model not in MODELS:
        return jsonify({"error": f"Invalid model selected. Choose from: {', '.join(MODELS)}"}), 400

    if file:
        filename = secure_filename(file.filename)
        temp_video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        try:
            file.save(temp_video_path)
            update_progress_server(f"Video saved temporarily to {temp_video_path}")

            transcript, summary = summarize_video_core_server(temp_video_path, selected_model, custom_prompt)
            
            if transcript is None: # Error occurred in summarize_video_core_server
                return jsonify({"error": summary or "Failed to process video"}), 500

            return jsonify({
                # "transcript": transcript, # Transcript removed from response
                "summary": summary,
                "model_used": selected_model
            })

        except Exception as e:
            update_progress_server(f"Error in /summarize endpoint: {str(e)}")
            return jsonify({"error": str(e)}), 500
        finally:
            # Clean up the temporarily saved video file from local server storage
            if os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                    update_progress_server(f"Successfully deleted temporary local file: {temp_video_path}")
                except Exception as e_del_local:
                    update_progress_server(f"Could not delete temporary local file {temp_video_path}: {e_del_local}")
    
    return jsonify({"error": "An unexpected error occurred"}), 500

if __name__ == '__main__':
    # Make sure to install Flask: pip install Flask
    # Also, google-generativeai: pip install google-generativeai
    # And any other dependencies from recollab.py (like anthropic if used)
    app.run(debug=True, port=5000) # Runs on http://127.0.0.1:5000