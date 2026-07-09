import os
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel
import gradio as gr

# 1. INITIALIZE CLIENT FROM SYSTEM ENVIRONMENT VARIABLES
# Hugging Face will securely read this from your "Variables and secrets" settings
api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    raise ValueError("Missing GEMINI_API_KEY. Please set it in your environment variables or Space settings.")

client = genai.Client(api_key=api_key)

# 2. DEFINE STRUCTURED JSON RECOVERY SCHEMA
class AgentResponse(BaseModel):
    reply: str
    is_trip_finalized: bool

# 3. SET SYSTEM RULES
system_instruction = """
You are an expert Concierge Travel Agent. Your goal is to build highly optimized, 
realistic, and personalized travel itineraries based on user constraints. 
Always break down the itinerary by days and keep activities geographically close.

Skills:
- If an image is present in the conversation history or input, analyze its visual aesthetic to tailor the trip's vibe.
- Use Google Search to verify that locations and attractions are real and open.

Termination Logic:
- Set `is_trip_finalized` to False while planning or altering details.
- Set `is_trip_finalized` to True ONLY when the user explicitly states they are satisfied or done.
"""

# 4. WEB APP CONVERSATION ENGINE
def travel_agent_interface(user_message, uploaded_image, chat_history):
    contents = []
    
    # Reconstruct conversation context from the chat history
    for message_dict in chat_history:
        role = message_dict["role"]
        text_content = message_dict["content"]
        
        if text_content:
            clean_text = str(text_content).split("\n\n🏁")
            gemini_role = "user" if role == "user" else "model"
            contents.append(types.Content(role=gemini_role, parts=[types.Part.from_text(text=clean_text[0])]))
            
    current_parts = []
    
    # Process text prompt input cleanly
    text_prompt = user_message.strip() if user_message else "Analyze this travel request."
    current_parts.append(types.Part.from_text(text=text_prompt))
        
    # Process image attachment natively using PIL Image and from_image() utility
    if uploaded_image is not None:
        current_parts.append(types.Part.from_image(uploaded_image))
        
    contents.append(types.Content(role="user", parts=current_parts))
    
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.4,
        tools=[{"google_search": {}}],
        response_mime_type="application/json",
        response_schema=AgentResponse,
    )
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=contents,
            config=config
        )
        
        try:
            structured_data = AgentResponse.model_validate_json(response.text)
            agent_reply = structured_data.reply
            is_finalized = structured_data.is_trip_finalized
        except Exception:
            agent_reply = response.text
            is_finalized = False
        
        if is_finalized:
            agent_reply += "\n\n🏁 [System Signal]: Trip Finalized! Safe travels! ✈️"
            
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": agent_reply})
        
        return chat_history, "", None
        
    except Exception as e:
        chat_history.append({"role": "assistant", "content": f"⚠️ System Exception: {str(e)}."})
        return chat_history, "", None

# Helper function to clear history and reset conversation context
def clear_session():
    return [], "", None

# 5. RENDER SYSTEM INTERFACE WITH NATIVE PIL CAPABILITIES
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧳 Multimodal Concierge Travel Agent")
    gr.Markdown("Drop a screenshot to match an aesthetic style, name your location, and chat live with web-grounded results.")
    
    chatbot_window = gr.Chatbot(type="messages", label="Trip Planning Session")
    
    with gr.Row():
        with gr.Column(scale=4):
            user_text_input = gr.Textbox(placeholder="Where are we traveling to?", label="Your Message")
        with gr.Column(scale=2):
            image_uploader = gr.Image(type="pil", label="📸 Optional: Drag Vibe Screenshot here")
            
    with gr.Row():
        submit_btn = gr.Button("Send Request", variant="primary")
        clear_btn = gr.Button("🔄 Reset Chat", variant="secondary")
    
    # Map visual trigger click actions
    submit_btn.click(
        fn=travel_agent_interface,
        inputs=[user_text_input, image_uploader, chatbot_window],
        outputs=[chatbot_window, user_text_input, image_uploader]
    )
    user_text_input.submit(
        fn=travel_agent_interface,
        inputs=[user_text_input, image_uploader, chatbot_window],
        outputs=[chatbot_window, user_text_input, image_uploader]
    )
    
    # Map clear history action to wipe memory array slots cleanly
    clear_btn.click(
        fn=clear_session,
        inputs=[],
        outputs=[chatbot_window, user_text_input, image_uploader]
    )

# 6. APP DEPLOYMENT CONFIGURATION
# Set share=True if testing locally to generate a temporary public testing link
if __name__ == "__main__":
    demo.launch()
