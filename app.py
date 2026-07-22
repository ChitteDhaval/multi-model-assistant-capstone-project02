"""
AI Multimodal Smart Knowledge Assistant
Main Gradio Application
"""

import gradio as gr
from modules.speech import speech_to_text, text_to_speech, get_llm_response
from modules.vision import caption_image, generate_image
from modules.rag import query_knowledge_base, get_available_topics

# ──────────────────────────────────────────────
# Custom CSS for premium UI
# ──────────────────────────────────────────────
custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}
.app-header {
    text-align: center;
    padding: 30px 20px 10px 20px;
    margin-bottom: 10px;
}
.app-header h1 {
    font-size: 2.2em !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 5px !important;
}
.app-header p {
    font-size: 1.1em;
    opacity: 0.8;
    margin-top: 0 !important;
}
.tab-nav button {
    font-size: 1.05em !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
}
.tab-nav button.selected {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
}
.primary-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 28px !important;
    font-weight: 600 !important;
    font-size: 1em !important;
}
.section-title {
    font-size: 1.2em !important;
    font-weight: 700 !important;
    color: #667eea;
    margin-bottom: 8px !important;
}
.info-banner {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
    border-left: 4px solid #667eea;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 10px 0;
    font-size: 0.95em;
}
.app-footer {
    text-align: center;
    padding: 20px;
    opacity: 0.6;
    font-size: 0.85em;
    margin-top: 20px;
}
"""

# ──────────────────────────────────────────────
# Handler Functions
# ──────────────────────────────────────────────


def handle_text_query(text):
    """Process a text query and return text + audio response"""
    if not text or text.strip() == "":
        return "⚠️ Please enter a question.", None
    response = get_llm_response(text)
    audio = text_to_speech(response)
    return response, audio


def handle_speech_query(audio):
    """Process speech input: transcribe → answer → speak"""
    if audio is None:
        return "⚠️ Please record or upload an audio file.", "", None
    transcribed = speech_to_text(audio)
    response = get_llm_response(transcribed)
    audio_out = text_to_speech(response)
    return transcribed, response, audio_out


def handle_image_caption(image):
    """Generate a caption for the uploaded image"""
    if image is None:
        return "⚠️ Please upload an image first."
    return caption_image(image)


def handle_image_generation(prompt):
    """Generate an image from a text prompt"""
    if not prompt or prompt.strip() == "":
        return None
    return generate_image(prompt)


def handle_rag_query(question):
    """Query the knowledge base using RAG"""
    if not question or question.strip() == "":
        return "⚠️ Please enter a question.", None
    answer = query_knowledge_base(question)
    audio = text_to_speech(answer)
    return answer, audio


# ──────────────────────────────────────────────
# Build Gradio UI
# ──────────────────────────────────────────────

with gr.Blocks(title="AI Multimodal Smart Knowledge Assistant") as demo:

    # ── Header ──
    gr.HTML("""
        <div class="app-header">
            <h1>🧠 AI Multimodal Smart Knowledge Assistant</h1>
            <p>Text • Speech • Vision • Knowledge — All in One Place</p>
        </div>
    """)

    # ── Tabs ──
    with gr.Tabs():

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # TAB 1 — Text & Speech
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        with gr.TabItem("🎤 Text & Speech", id="tab-speech"):
            gr.HTML('<div class="info-banner">💡 Type a question or record your voice — get answers in both text and speech!</div>')

            with gr.Row(equal_height=True):
                # ── Text Input Section ──
                with gr.Column(scale=1):
                    gr.HTML('<div class="section-title">⌨️ Text Input</div>')
                    text_input = gr.Textbox(
                        label="Your Question",
                        placeholder="e.g., What is machine learning?",
                        lines=3,
                        elem_id="text-input",
                    )
                    text_btn = gr.Button("🚀 Ask via Text", elem_classes=["primary-btn"], elem_id="text-btn")

                # ── Speech Input Section ──
                with gr.Column(scale=1):
                    gr.HTML('<div class="section-title">🎙️ Speech Input</div>')
                    audio_input = gr.Audio(
                        label="Record or Upload Audio",
                        type="filepath",
                        sources=["microphone", "upload"],
                        elem_id="audio-input",
                    )
                    speech_btn = gr.Button("🎤 Ask via Speech", elem_classes=["primary-btn"], elem_id="speech-btn")

            gr.HTML("<hr style='border: none; border-top: 1px solid rgba(128,128,128,0.2); margin: 20px 0;'>")

            # ── Response Section ──
            gr.HTML('<div class="section-title">📝 Response</div>')
            transcribed_text = gr.Textbox(label="🔤 Transcribed Text (from speech)", interactive=False, elem_id="transcribed-text")
            response_text = gr.Textbox(label="💬 AI Response", lines=6, interactive=False, elem_id="response-text")
            response_audio = gr.Audio(label="🔊 Audio Response", type="filepath", elem_id="response-audio")

            # ── Event Handlers ──
            text_btn.click(
                fn=handle_text_query,
                inputs=[text_input],
                outputs=[response_text, response_audio],
            )
            speech_btn.click(
                fn=handle_speech_query,
                inputs=[audio_input],
                outputs=[transcribed_text, response_text, response_audio],
            )

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # TAB 2 — Vision
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        with gr.TabItem("🖼️ Vision", id="tab-vision"):
            gr.HTML('<div class="info-banner">💡 Upload an image for AI captioning or generate images from text descriptions!</div>')

            with gr.Row(equal_height=True):
                # ── Image Captioning ──
                with gr.Column(scale=1):
                    gr.HTML('<div class="section-title">📸 Image Captioning</div>')
                    image_upload = gr.Image(
                        label="Upload Image",
                        type="filepath",
                        height=300,
                        elem_id="image-upload",
                    )
                    caption_btn = gr.Button("✨ Generate Caption", elem_classes=["primary-btn"], elem_id="caption-btn")
                    caption_output = gr.Textbox(
                        label="📝 Generated Caption",
                        lines=4,
                        interactive=False,
                        elem_id="caption-output",
                    )

                # ── Image Generation ──
                with gr.Column(scale=1):
                    gr.HTML('<div class="section-title">🎨 Image Generation</div>')
                    image_prompt = gr.Textbox(
                        label="Text Prompt",
                        placeholder="e.g., A futuristic city at sunset with flying cars",
                        lines=3,
                        elem_id="image-prompt",
                    )
                    generate_btn = gr.Button("🖌️ Generate Image", elem_classes=["primary-btn"], elem_id="generate-btn")
                    generated_image = gr.Image(
                        label="🖼️ Generated Image",
                        type="pil",
                        height=300,
                        elem_id="generated-image",
                    )

            # ── Event Handlers ──
            caption_btn.click(
                fn=handle_image_caption,
                inputs=[image_upload],
                outputs=[caption_output],
            )
            generate_btn.click(
                fn=handle_image_generation,
                inputs=[image_prompt],
                outputs=[generated_image],
            )

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # TAB 3 — Knowledge Base (RAG)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        with gr.TabItem("📚 Knowledge Base", id="tab-rag"):
            gr.HTML('<div class="info-banner">💡 Ask questions about College, Tourism, Healthcare, Agriculture, Library, Museums, or Historical Monuments!</div>')

            # ── Topic Pills ──
            topics = get_available_topics()
            if topics:
                topic_str = " &nbsp;•&nbsp; ".join([f"📌 {t}" for t in topics])
                gr.HTML(f"""
                    <div style="background: linear-gradient(135deg, rgba(102,126,234,0.08), rgba(118,75,162,0.08));
                                border-radius: 12px; padding: 16px; margin: 10px 0; text-align: center;">
                        <strong>Available Topics:</strong><br>{topic_str}
                    </div>
                """)

            gr.HTML('<div class="section-title">❓ Ask a Question</div>')
            rag_question = gr.Textbox(
                label="Your Question",
                placeholder="e.g., What are UNESCO World Heritage Sites?",
                lines=2,
                elem_id="rag-question",
            )

            with gr.Row():
                rag_btn = gr.Button("🔍 Search Knowledge Base", elem_classes=["primary-btn"], elem_id="rag-btn")
                rag_clear = gr.ClearButton(components=[], value="🗑️ Clear", elem_id="rag-clear")

            gr.HTML('<div class="section-title">📖 Answer</div>')
            rag_answer = gr.Textbox(label="Knowledge Base Answer", lines=8, interactive=False, elem_id="rag-answer")
            rag_audio = gr.Audio(label="🔊 Listen to Answer", type="filepath", elem_id="rag-audio")

            # ── Example Questions ──
            gr.Examples(
                examples=[
                    ["What are the different types of tourism?"],
                    ["Tell me about the Taj Mahal"],
                    ["What is preventive healthcare?"],
                    ["How does modern agricultural technology work?"],
                    ["What services do libraries offer?"],
                    ["Tell me about famous museums in the world"],
                    ["What is the college admission process?"],
                ],
                inputs=rag_question,
                label="💡 Try these example questions",
            )

            # ── Event Handlers ──
            rag_btn.click(
                fn=handle_rag_query,
                inputs=[rag_question],
                outputs=[rag_answer, rag_audio],
            )
            rag_clear.add([rag_question, rag_answer, rag_audio])

    # ── Footer ──
    gr.HTML("""
        <div class="app-footer">
            <p>🧠 AI Multimodal Smart Knowledge Assistant | Built with Gradio, Groq, LangChain & HuggingFace</p>
            <p>Capstone Project — IBM Internship Program</p>
        </div>
    """)

# ──────────────────────────────────────────────
# Launch
# ──────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=True,
        show_error=True,
        ssr_mode=False,
        css=custom_css,
    )
