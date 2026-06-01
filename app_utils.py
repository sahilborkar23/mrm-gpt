import streamlit as st
from llama_index.core import StorageContext,load_index_from_storage,Settings
from llama_index.postprocessor.flag_embedding_reranker import (
    FlagEmbeddingReranker,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
import time
import openai
from llama_index.llms.openai import OpenAI as OpenAiLlm
from llama_index.core.memory import ChatSummaryMemoryBuffer
from llama_index.core.llms import ChatMessage, MessageRole
import tiktoken


def update_multiselect_style():
    st.markdown(
        """
        <style>
            .stMultiSelect [data-baseweb="tag"] {
                height: fit-content;
            }
            .stMultiSelect [data-baseweb="tag"] span[title] {
                white-space: normal; max-width: 100%; overflow-wrap: anywhere;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def update_selectbox_style():
    st.markdown(
        """
        <style>
            .stSelectbox [data-baseweb="select"] div[aria-selected="true"] {
                white-space: normal; overflow-wrap: anywhere;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

@st.cache_resource(show_spinner=False)
def load_data(embeddingModel,llmModel,temperature,maxTokens,vectorStoreDir):
    with st.spinner(text="Loading and indexing the Regulatory docs – hang tight! This should only take a minute!."):
        embed_model=OpenAIEmbedding(model=embeddingModel)
        llm = OpenAI(model=llmModel, temperature=temperature, max_tokens=maxTokens)

        Settings.llm = llm
        Settings.embed_model = embed_model
        storage_context = StorageContext.from_defaults(persist_dir=vectorStoreDir)
        index = load_index_from_storage(storage_context,embed_model=embed_model,llm=llm)        

        return index
    
@st.cache_resource(show_spinner=False)
def load_reranker(rerankModel):
    with st.spinner(text="Loading necessary models and to memory – hang tight! This should only take a minute!."):
        ranker = FlagEmbeddingReranker(model=rerankModel, top_n=5)               
        return ranker
    
def stream_data(response_string,sleep):
    for word in response_string.split(" "):
        yield word + " "
        time.sleep(sleep)
    
def load_chat_engine(type,index,model,temperature,max_tokens,context_prompt_template,top_k,rerank,filters,memory = None):
    if (type == 'context'):
        llm = OpenAI(model=model, temperature=temperature, max_tokens=max_tokens)
        chat_engine = index.as_chat_engine(chat_mode='context',system_prompt=context_prompt_template,llm=llm, verbose=True,similarity_top_k = top_k,node_postprocessors=[rerank],filters = filters)
        return chat_engine
    elif (type == 'follow up'):
        llm = OpenAI(model=model, temperature=temperature, max_tokens=max_tokens)
        chat_engine = index.as_chat_engine(chat_mode='context',memory = memory,system_prompt=context_prompt_template,llm=llm, verbose=True,similarity_top_k = top_k,node_postprocessors=[rerank],filters = filters)
        return chat_engine
    else:
        st.write("Error in loading chat engine")
        return None

def print_save_responses_sources(response,print_source,pdfServer):
    # Write and save Responses
    st.write_stream(stream_data(response.response,0.02))
    message = {"role": "assistant", "content": response.response}
    # st.session_state.messages.append(message)

    if print_source == 'Yes':
        i = 0

        for res in response.source_nodes:
            st.write('***************************')            
            st.write_stream(stream_data(":large_orange_diamond: :orange[SOURCE] " + ":orange[{}:]".format(str(i)) ,0.02))
            st.write_stream(stream_data(res.get_content(),0.0002))
            st.write_stream(stream_data(":violet[Document Name] :   :book:  {}".format(res.metadata["doc"]),0.02))
            st.write_stream(stream_data(":red[Document Section] :   :mag_right:  {}".format(res.metadata["title"]),0.02))

            pdf_link = pdfServer + res.metadata["doc"].replace("&","and").replace(" ","%20") +".pdf?page=" + str(res.metadata["page_idx"])
            st.markdown(f'<a href="{pdf_link}" style="display: inline-block; padding: 12px 20px; background-color: #4CAF50; color: white; text-align: center; text-decoration: none; font-size: 16px; border-radius: 4px;">Click for Source :link: </a>',unsafe_allow_html=True)

            message["Source " + str(i) + ":"] =  res.get_content()
            message["Source " + str(i) + " Document Name: "] =  res.metadata["doc"]
            message["Source " + str(i) + " Document Section: "] =  res.metadata["title"]
            message["Source " + str(i) + " Document Link: "] =  pdf_link
            
            i+=1

    return (message)
#        st.session_state.messages.append(message)  

def get_reformulated_question_with_context(model,contexted_prompt):
    completion = openai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": contexted_prompt}
        ]
    )
    return completion.choices[0].message.content

def load_summarizer_and_memory(model,max_tokens, token_limit):
    chat_history = []
    summarizer_llm = OpenAiLlm(model_name=model, max_tokens=max_tokens)
    tokenizer_fn = tiktoken.encoding_for_model(model).encode
    memory = ChatSummaryMemoryBuffer.from_defaults(
        chat_history=chat_history,
        llm=summarizer_llm,
        token_limit=token_limit,
        tokenizer_fn=tokenizer_fn,
    )
    return memory         

def get_history_from_memory(memory):
    chat_history_str = ''
    i = 1
    for mem in memory.get():
        mem_dict = mem.dict()
        if(mem_dict['role'].split("'")[0] == 'user'):
            chat_history_str = chat_history_str + "Question " + str(i) + " : "
        elif (mem_dict['role'].split("'")[0] == 'assistant'):
            chat_history_str = chat_history_str + "Answer " + str(i) + " : "
            i+=1
        elif (mem_dict['role'].split("'")[0] == 'system'):
            chat_history_str = chat_history_str
       
            
        chat_history_str = chat_history_str + mem_dict['content']
        chat_history_str = chat_history_str + """

    """

    return chat_history_str