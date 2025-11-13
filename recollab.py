import time
import google.generativeai as genai
from datetime import datetime
import re
import anthropic # Retained as it was in the provided code, ensure it's needed for core logic
import argparse

# Configure the API key
# IMPORTANT: Replace with your actual API key or use environment variables
genai.configure(api_key="AIzaSyBeKCYPCLqkprxQxDaQWK_OOlbjtKw-BNM")

# Available models (can be passed as an argument)
MODELS = [
    "gemini-1.5-flash-002",
    "gemini-2.0-flash",
    "gemini-2.5-flash-preview-04-17"
]

def update_progress(message):
    """Prints the progress message to the console."""
    print(f"PROGRESS: {message}")

def parse_response(response_text, custom_prompt):
    """
    Parse the LLM response to separate transcript and summary.
    Handles both structured and unstructured responses based on custom prompt.
    """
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
                # The note about unspecified output has been removed as per request.
                return response_text, response_text
    except Exception as e:
        update_progress(f"Error parsing response: {str(e)}")
        return response_text, f"Error parsing response: {str(e)}"

def summarize_video_core(video_file_path, selected_model, user_prompt=""):
    """
    Core logic to upload a video, generate content using a generative model,
    and parse the response into transcript and summary.
    """
    try:
        update_progress(f"Uploading video file: {video_file_path} (Using {selected_model})")
        video_file = genai.upload_file(path=video_file_path)
        update_progress(f"Upload initiated. Waiting for processing...")

        while video_file.state.name == "PROCESSING":
            update_progress(f"Processing video with {selected_model}... Please wait.")
            time.sleep(10) # Wait for 10 seconds before checking status again
            video_file = genai.get_file(video_file.name) # Refresh file state

        if video_file.state.name == "FAILED":
            update_progress(f"File upload failed for {video_file_path}.")
            raise ValueError(f"File upload failed: {video_file.name}")
        
        update_progress(f"Upload completed for {video_file_path}. Video URI: {video_file.uri}")

        if not user_prompt or user_prompt.isspace():
            current_date = datetime.now().strftime("%B %d, %Y")
            prompt_template = f"""Please analyze the video and provide a detailed response in the following format:

## Transcript:
Provide a detailed transcript of the video with timestamps in [HH:MM:SS] format before each speaker's dialogue.

## Summary:
Meeting/Video Title:
Date: {current_date}

Participants:
[List all speakers with their designations]

Key Points (with timestamps):
- For each key point, include the timestamp [HH:MM:SS] where it was discussed
- Organize points by topic/speaker
- Include direct quotes when relevant

Discussion Topics:
[For each major topic discussed]:
- Topic name
- Timestamp range [HH:MM:SS - HH:MM:SS]
- Key points and decisions made
- Relevant speakers

Action Items:
[List action items with]:
- Assigned person
- Timestamp when discussed [HH:MM:SS]
- Due date (if mentioned)
- Priority/status (if mentioned)

Conclusions:
[Summary of final decisions and next steps with timestamps]

Note: Please ensure all summaries and points are supported by specific timestamps from the video to maintain accuracy.
IMPORTANT: Your response MUST include both the "## Transcript:" and "## Summary:" section headers exactly as shown above.
CRITICAL: You MUST generate BOTH a transcript AND a summary. Do not skip either section."""
            final_prompt = prompt_template
            is_default_prompt = True
        else:
            final_prompt = user_prompt
            is_default_prompt = False

        update_progress(f"Generating content using {selected_model}...")
        model = genai.GenerativeModel(model_name=selected_model)
        # Pass the video file URI directly to the model
        response = model.generate_content([video_file, final_prompt], request_options={"timeout": 1000}) # Increased timeout

        transcript, summary = parse_response(response.text, final_prompt if not is_default_prompt else "")
        
        if is_default_prompt and (not transcript or not summary):
            timestamp_pattern = r'\[\d{2}:\d{2}:\d{2}\]'
            paragraphs = response.text.split('\n\n')
            transcript_paragraphs = [p for p in paragraphs if re.search(timestamp_pattern, p)]
            summary_paragraphs = [p for p in paragraphs if not re.search(timestamp_pattern, p)]
            
            if transcript_paragraphs:
                transcript = "\n\n".join(transcript_paragraphs)
            if summary_paragraphs:
                summary = "\n\n".join(summary_paragraphs)
            
            if not transcript and not summary:
                transcript = response.text
                summary = response.text
            elif not transcript:
                transcript = "No transcript section found. The model did not generate a transcript."
            elif not summary:
                summary = "No summary section found. The model did not generate a summary."

        update_progress(f"Processing completed with {selected_model}!")
        return transcript, summary

    except Exception as e:
        update_progress(f"Error occurred while using {selected_model}: {str(e)}")
        # Consider how to handle the video file if an error occurs after upload
        # genai.delete_file(video_file.name) # Example: clean up uploaded file
        return None, f"An error occurred: {str(e)}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize a video using Generative AI.")
    parser.add_argument("video_path", help="Path to the video file.")
    parser.add_argument("--model", default=MODELS[0], choices=MODELS, help="Generative model to use.")
    parser.add_argument("--prompt", default="", help="Custom prompt for the model. If empty, a default prompt is used.")
    
    args = parser.parse_args()

    update_progress(f"Starting video summarization for: {args.video_path}")
    update_progress(f"Using model: {args.model}")
    if args.prompt:
        update_progress(f"Using custom prompt: {args.prompt}")
    else:
        update_progress("Using default prompt.")

    transcript, summary = summarize_video_core(args.video_path, args.model, args.prompt)

    if transcript is not None and summary is not None:
        update_progress("\n--- Transcript ---")
        print(transcript)
        update_progress("\n--- Summary ---")
        print(summary)
    else:
        update_progress("Failed to generate transcript and summary.")
        if summary: # This would contain the error message from summarize_video_core
             print(f"Error details: {summary}")

    # Example of how to clean up the uploaded file after processing
    # This part needs careful handling, as video_file object is not directly available here
    # You might need to return the video_file.name from summarize_video_core if you want to delete it here.
    # For now, deletion is commented out in summarize_video_core.
    # If you want to delete, you'd do something like:
    # if video_file_name_to_delete:
    #     try:
    #         genai.delete_file(video_file_name_to_delete)
    #         update_progress(f"Successfully deleted uploaded file: {video_file_name_to_delete}")
    #     except Exception as e:
    #         update_progress(f"Could not delete file {video_file_name_to_delete}: {e}")