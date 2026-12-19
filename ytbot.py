# Import necessary libraries for the YouTube bot
import os
import re  # For extracting video ID from YouTube URLs
import gradio as gr
from dotenv import load_dotenv  # For loading credentials from a local .env file
from youtube_transcript_api import YouTubeTranscriptApi  # For extracting transcripts from YouTube videos
from langchain.text_splitter import RecursiveCharacterTextSplitter  # For splitting text into manageable segments
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams  # For managing model parameters
from ibm_watsonx_ai.foundation_models.utils.enums import DecodingMethods  # For defining decoding methods
from langchain_ibm import WatsonxLLM, WatsonxEmbeddings  # For interacting with IBM watsonx.ai LLM and embeddings
from langchain_community.vectorstores import FAISS  # For efficient vector storage and similarity search
from langchain.chains import LLMChain  # For creating chains of operations with LLMs
from langchain.prompts import PromptTemplate  # For defining prompt templates

# Removed unused imports from the Coursera Skills Network lab template:
# - from ibm_watsonx_ai import APIClient (unused; credentials are passed directly to LangChain wrappers)
# - from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes
# - from ibm_watsonx_ai.foundation_models.utils import get_embedding_model_specs
# - from ibm_watsonx_ai.foundation_models.utils.enums import EmbeddingTypes

# Load environment variables from a local .env file (if present)
# Copy .env.example to .env and fill in your IBM watsonx.ai credentials before running locally.
load_dotenv()
 
def get_video_id(url):
    """Extract the 11-character YouTube video ID from common YouTube URL formats."""
    if not url or not isinstance(url, str):
        return None

    # Original Skills Network regex only matched https://www.youtube.com/watch?v=...
    # pattern = r'https:\/\/www\.youtube\.com\/watch\?v=([a-zA-Z0-9_-]{11})'
    pattern = (
        r'(?:https?://)?(?:www\.|m\.)?'
        r'(?:youtube\.com/(?:watch\?(?:.*&)?v=|embed/|shorts/)|youtu\.be/)'
        r'([a-zA-Z0-9_-]{11})'
    )
    match = re.search(pattern, url.strip())
    return match.group(1) if match else None


def get_transcript(url):
    """Fetch the English transcript for a YouTube video (preferring manual over auto-generated)."""
    # Extract the video ID from the URL
    video_id = get_video_id(url)
    if not video_id:
        return None

    # Create a YouTubeTranscriptApi() object (requires youtube-transcript-api>=1.0.0)
    ytt_api = YouTubeTranscriptApi()

    try:
        # Fetch the list of available transcripts for the given YouTube video
        transcripts = ytt_api.list(video_id)
    except Exception:
        return None

    transcript = None
    for t in transcripts:
        # Check if the transcript's language is English
        if t.language_code == 'en':
            if t.is_generated:
                # If no transcript has been set yet, use the auto-generated one
                if transcript is None:
                    transcript = t.fetch()
            else:
                # If a manually created transcript is found, use it (overrides auto-generated)
                transcript = t.fetch()
                break  # Prioritize the manually created transcript, exit the loop

    return transcript if transcript else None


def process(transcript):
    """Format fetched transcript entries into a single timestamped string."""
    if not transcript:
        return ""

    # Initialize an empty string to hold the formatted transcript
    txt = ""

    # Loop through each entry in the transcript
    for i in transcript:
        try:
            # youtube-transcript-api>=1.0.0 returns snippet objects with .text and .start attributes
            # (Older v0.6.x returned dicts: i['text'] and i['start'])
            txt += f"Text: {i.text} Start: {i.start}\n"
        except (AttributeError, TypeError):
            # Skip any malformed entry missing 'text' or 'start'
            pass

    # Return the processed transcript as a single string
    return txt
 
def chunk_transcript(processed_transcript, chunk_size=200, chunk_overlap=20):
    # Initialize the RecursiveCharacterTextSplitter with specified chunk size and overlap
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
 
    # Split the transcript into chunks
    chunks = text_splitter.split_text(processed_transcript)
    return chunks
 
 
def setup_credentials():
    """
    Load IBM watsonx.ai credentials and model configuration from environment variables.

    --- Coursera Skills Network Note ---
    Inside the IBM/Coursera Skills Network IDE, authentication was auto-injected and
    `project_id = "skills-network"` worked without an API key:
        credentials = Credentials(url="https://us-south.ml.cloud.ibm.com")
        client = APIClient(credentials)
        project_id = "skills-network"

    Outside that virtual lab, you MUST provide your own IBM Cloud API key and
    watsonx.ai project ID via environment variables (or a local .env file):
        WATSONX_APIKEY=your_ibm_cloud_api_key
        WATSONX_PROJECT_ID=your_watsonx_project_id
        WATSONX_URL=https://us-south.ml.cloud.ibm.com  # adjust for your region
    """
    model_id = os.getenv("WATSONX_LLM_MODEL_ID", "ibm/granite-4-h-small")
    url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
    api_key = os.getenv("WATSONX_APIKEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")

    missing = []
    if not api_key:
        missing.append("WATSONX_APIKEY")
    if not project_id:
        missing.append("WATSONX_PROJECT_ID")

    if missing:
        raise ValueError(
            "Missing required IBM watsonx.ai environment variable(s): "
            f"{', '.join(missing)}. "
            "Copy `.env.example` to `.env`, add your IBM Cloud API key and "
            "watsonx.ai Project ID, and restart the app. "
            "See README.md for setup instructions."
        )

    credentials = {
        "url": url,
        "apikey": api_key,
    }

    return model_id, credentials, project_id


def define_parameters():
    # Return a dictionary containing the parameters for the watsonx.ai model
    return {
        # Set the decoding method to GREEDY for deterministic, repeatable output
        GenParams.DECODING_METHOD: DecodingMethods.GREEDY,

        # Specify the maximum number of new tokens to generate
        GenParams.MAX_NEW_TOKENS: 900,
    }


def initialize_watsonx_llm(model_id, credentials, project_id, parameters):
    # Create and return an instance of WatsonxLLM with the specified configuration
    return WatsonxLLM(
        model_id=model_id,              # Model ID for the LLM
        url=credentials["url"],         # IBM watsonx.ai service URL
        apikey=credentials["apikey"],   # IBM Cloud API key (required outside Skills Network)
        project_id=project_id,          # Your IBM watsonx.ai project ID
        params=parameters               # Generation parameters
    )


def setup_embedding_model(credentials, project_id):
    # Override via WATSONX_EMBEDDING_MODEL_ID in .env if desired
    embedding_model_id = os.getenv(
        "WATSONX_EMBEDDING_MODEL_ID",
        "ibm/granite-embedding-278m-multilingual",
    )
    # Create and return an instance of WatsonxEmbeddings with the specified configuration
    return WatsonxEmbeddings(
        model_id=embedding_model_id,    # Embedding model ID (ibm/granite-embedding-278m-multilingual)
        url=credentials["url"],         # IBM watsonx.ai service URL
        apikey=credentials["apikey"],   # IBM Cloud API key (required outside Skills Network)
        project_id=project_id           # Your IBM watsonx.ai project ID
    )


def create_faiss_index(chunks, embedding_model):
    """
    Create a FAISS index from text chunks using the specified embedding model.

    :param chunks: List of text chunks
    :param embedding_model: The embedding model to use
    Returns:
        FAISS: In-memory FAISS vector store index
    """
    # Use the FAISS library to create an index from the provided text chunks
    return FAISS.from_texts(chunks, embedding_model)


def perform_similarity_search(faiss_index, query, k=3):
    """
    Search for specific queries within the embedded transcript using the FAISS index.

    :param faiss_index: The FAISS index containing embedded text chunks
    :param query: The text input for the similarity search
    :param k: The number of similar results to return (default is 3)
    Returns:
        list: List of similar document chunks
    """
    # Perform the similarity search using the FAISS index
    results = faiss_index.similarity_search(query, k=k)
    return results


def create_summary_prompt():
    """
    Create a PromptTemplate for summarizing a YouTube video transcript.

    Returns:
        PromptTemplate: PromptTemplate object for summarization
    """
    # Note: These special header tokens come from the original Skills Network lab template
    # (Llama-3 style). If you switch to a different model, consider adapting this template
    # to that model's preferred chat/prompt format. See IMPROVEMENTS.md for details.
    template = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are an AI assistant tasked with summarizing YouTube video transcripts. Provide concise, informative summaries that capture the main points of the video content.
 
    Instructions:
    1. Summarize the transcript in a single concise paragraph.
    2. Ignore any timestamps in your summary.
    3. Focus on the spoken content (Text) of the video.
 
    Note: In the transcript, "Text" refers to the spoken words in the video, and "start" indicates the timestamp when that part begins in the video.<|eot_id|><|start_header_id|>user<|end_header_id|>
    Please summarize the following YouTube video transcript:
 
    {transcript}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """

    # Create the PromptTemplate object with the defined template
    prompt = PromptTemplate(
        input_variables=["transcript"],
        template=template
    )

    return prompt


def create_summary_chain(llm, prompt, verbose=True):
    """
    Create an LLMChain for generating summaries.

    :param llm: Language model instance
    :param prompt: PromptTemplate instance
    :param verbose: Boolean to enable verbose output (default: True)
    Returns:
        LLMChain: LLMChain instance for summarization
    """
    return LLMChain(llm=llm, prompt=prompt, verbose=verbose)


def retrieve(query, faiss_index, k=7):
    """
    Retrieve relevant context from the FAISS index based on the user's query.

    Parameters:
        query (str): The user's query string.
        faiss_index (FAISS): The FAISS index containing the embedded documents.
        k (int, optional): The number of most relevant documents to retrieve (default is 7).

    Returns:
        list: A list of the k most relevant documents (or document chunks).
    """
    relevant_context = faiss_index.similarity_search(query, k=k)
    return relevant_context
 
def create_qa_prompt_template():
    """
    Create a PromptTemplate for question answering based on video content.
    Returns:
        PromptTemplate: A PromptTemplate object configured for Q&A tasks.
    """
   
    # Note: These special header tokens come from the original Skills Network lab template
    # (Llama-3 style). Adapt this template if you switch to another LLM family.
    qa_template = """
    <|begin_of_text|><|start_header_id|>system<|end_header_id|>
    You are an expert assistant providing detailed and accurate answers based on the following video content. Your responses should be:
    1. Precise and free from repetition
    2. Consistent with the information provided in the video
    3. Well-organized and easy to understand
    4. Focused on addressing the user's question directly
    If you encounter conflicting information in the video content, use your best judgment to provide the most likely correct answer based on context.
    Note: In the transcript, "Text" refers to the spoken words in the video, and "start" indicates the timestamp when that part begins in the video.<|eot_id|>
 
    <|start_header_id|>user<|end_header_id|>
    Relevant Video Context: {context}
    Based on the above context, please answer the following question:
    {question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    # Create the PromptTemplate object
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=qa_template
    )
    return prompt_template
 
 
def create_qa_chain(llm, prompt_template, verbose=True):
    """
    Create an LLMChain for question answering.
 
    Args:
        llm: Language model instance
            The language model to use in the chain (e.g., WatsonxGranite).
        prompt_template: PromptTemplate
            The prompt template to use for structuring inputs to the language model.
        verbose: bool, optional (default=True)
            Whether to enable verbose output for the chain.
 
    Returns:
        LLMChain: An instantiated LLMChain ready for question answering.
    """
   
    return LLMChain(llm=llm, prompt=prompt_template, verbose=verbose)
 
 
def generate_answer(question, faiss_index, qa_chain, k=7):
    """
    Retrieve relevant context and generate an answer based on user input.

    Args:
        question: str
            The user's question.
        faiss_index: FAISS
            The FAISS index containing the embedded documents.
        qa_chain: LLMChain
            The question-answering chain (LLMChain) to use for generating answers.
        k: int, optional (default=7)
            The number of relevant documents to retrieve.

    Returns:
        str: The generated answer to the user's question.
    """

    # Retrieve relevant context
    relevant_context = retrieve(question, faiss_index, k=k)

    # Generate answer using the QA chain
    answer = qa_chain.predict(context=relevant_context, question=question)

    return answer


# Simple in-memory state to store the last fetched transcript and its source URL
fetched_transcript = None
processed_transcript = ""
current_video_url = None


def _ensure_transcript(video_url):
    """Fetch and cache the transcript when the URL is new or not yet loaded."""
    global fetched_transcript, processed_transcript, current_video_url

    video_url = (video_url or "").strip()
    if not video_url:
        return None, "Please provide a valid YouTube URL."

    video_id = get_video_id(video_url)
    if not video_id:
        return None, "Invalid YouTube URL. Please enter a standard watch, youtu.be, shorts, or embed link."

    if current_video_url != video_url or not processed_transcript:
        fetched_transcript = get_transcript(video_url)
        processed_transcript = process(fetched_transcript)
        if not processed_transcript:
            current_video_url = None
            return None, (
                f"No English transcript found (or transcripts are disabled) for video ID: {video_id}."
            )
        current_video_url = video_url
        return processed_transcript, f"Transcript loaded for video ID: {video_id}"

    return processed_transcript, f"Using cached transcript for video ID: {video_id}"


def summarize_video(video_url):
    """
    Generate a concise summary of the YouTube video's transcript.

    Args:
        video_url (str): The URL of the YouTube video.

    Returns:
        tuple[str, str]: (summary_or_error_message, transcript_status_message)
    """
    transcript_text, status = _ensure_transcript(video_url)
    if not transcript_text:
        return status, status

    try:
        # Step 1: Load IBM watsonx.ai credentials from environment / .env
        model_id, credentials, project_id = setup_credentials()

        # Step 2: Initialize watsonx.ai LLM for summarization
        llm = initialize_watsonx_llm(model_id, credentials, project_id, define_parameters())

        # Step 3: Create the summary prompt and chain
        summary_prompt = create_summary_prompt()
        summary_chain = create_summary_chain(llm, summary_prompt)

        # Step 4: Generate the video summary
        summary = summary_chain.run({"transcript": transcript_text})
        return summary, status
    except Exception as e:
        return f"Error generating summary: {e}", status


def answer_question(video_url, user_question):
    """
    Retrieve relevant context from the FAISS index and answer the user's question.

    Args:
        video_url (str): The URL of the YouTube video.
        user_question (str): The question posed by the user regarding the video.

    Returns:
        tuple[str, str]: (answer_or_error_message, transcript_status_message)
    """
    user_question = (user_question or "").strip()
    if not user_question:
        return "Please enter a question about the video.", "Waiting for a question."

    transcript_text, status = _ensure_transcript(video_url)
    if not transcript_text:
        return status, status

    try:
        # Step 1: Chunk the transcript (only for Q&A)
        chunks = chunk_transcript(transcript_text)

        # Step 2: Load IBM watsonx.ai credentials from environment / .env
        model_id, credentials, project_id = setup_credentials()

        # Step 3: Initialize watsonx.ai LLM for Q&A
        llm = initialize_watsonx_llm(model_id, credentials, project_id, define_parameters())

        # Step 4: Create FAISS index for transcript chunks
        embedding_model = setup_embedding_model(credentials, project_id)
        faiss_index = create_faiss_index(chunks, embedding_model)

        # Step 5: Set up the Q&A prompt and chain
        qa_prompt = create_qa_prompt_template()
        qa_chain = create_qa_chain(llm, qa_prompt)

        # Step 6: Generate the answer using the FAISS index
        answer = generate_answer(user_question, faiss_index, qa_chain)
        return answer, status
    except Exception as e:
        return f"Error answering question: {e}", status


with gr.Blocks() as interface:

    gr.Markdown(
        "<h2 style='text-align: center;'>YouTube Video Summarizer and Q&A</h2>"
    )

    # Input field for YouTube URL
    video_url = gr.Textbox(label="YouTube Video URL", placeholder="Enter the YouTube Video URL")

    # Outputs for summary and answer
    summary_output = gr.Textbox(label="Video Summary", lines=5)
    question_input = gr.Textbox(label="Ask a Question About the Video", placeholder="Ask your question")
    answer_output = gr.Textbox(label="Answer to Your Question", lines=5)

    # Buttons for selecting functionalities
    summarize_btn = gr.Button("Summarize Video")
    question_btn = gr.Button("Ask a Question")

    # Display status message for transcript fetch
    transcript_status = gr.Textbox(label="Transcript Status", interactive=False)

    # Set up button actions
    summarize_btn.click(
        summarize_video,
        inputs=video_url,
        outputs=[summary_output, transcript_status],
    )
    question_btn.click(
        answer_question,
        inputs=[video_url, question_input],
        outputs=[answer_output, transcript_status],
    )


if __name__ == "__main__":
    # For local development, bind to localhost (127.0.0.1) on port 7860.
    # In the Coursera Skills Network IDE (or inside Docker), server_name="0.0.0.0" was used:
    # interface.launch(server_name="0.0.0.0", server_port=7860)
    interface.launch(server_name="127.0.0.1", server_port=7860)
