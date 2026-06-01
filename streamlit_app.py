# Importing Libraries
import streamlit as st
# from llama_index.core import StorageContext,load_index_from_storage,Settings
from llama_index.core.vector_stores import ExactMatchFilter, FilterCondition, MetadataFilters
# from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
import openai
import yaml
import app_utils as appu


#Random UI
appu.update_selectbox_style()
appu.update_multiselect_style()


#Load Configurations and keys
with open('configs.yaml', 'r') as file:
    configs = yaml.safe_load(file)

vectorStores = configs['vectorStore']
embedConfig = configs['embedConfig']
chatConfig = configs['chatConfig']
promptConfig = configs['promptConfig']
modelConfig = configs['modelConfig']
pdfServer = configs['pdfServer']

e_opt = [k for k in vectorStores["documents"].keys()]
openai.api_key = st.secrets["openai_key"]

#BASE UI
st.header("Chat with the Regulatory Docs 💬 📚",divider="grey")
st.subheader(":red[By MRM-GPT] 	:registered: ")

if "messages" not in st.session_state.keys(): # Initialize the chat message history
    st.session_state.messages = [
        {"role": "assistant", "content": "Ask me a question about Regulatory Guidelines for Internal Models!"}
    ]

gif_url = "https://i.giphy.com/media/v1.Y2lkPTc5MGI3NjExbTRwNnhxNnE3dW1jZmI1cGV0NmlrdzloaXd5d3Y5OTRycTJkbTlzdyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/heIX5HfWgEYlW/giphy.gif"
html_code = f"""<div style="display: flex; justify-content: left;"> <img src="{gif_url}" width="300" height="300"> </div> """
st.markdown(html_code, unsafe_allow_html=True)
#Sidebar interface
with st.sidebar:
    st.title("OPTIONS:")
    chat_mode_button = st.radio("Select the Chat Mode: ", chatConfig['chat_mode'],key='chat_mode_button')
    print_source_button = st.radio("Do you want the sources to be printed? : ", chatConfig['print_source'],key='print_source_button')
    st.write("Additional Prompting:")
   
    with st.popover("Type your prompt!",help = "Additional Prompt"):
        st.markdown("This is to customize how you would like MRM-GPT to respond to your questions! :sunglasses:")
        adnl_prompt = st.text_input("For example, you can ask MRM-GPT to be as breief as possible, or even explain it to you like you are very new to the concepts !")
    st.write(":red[Your Prompt] : ", adnl_prompt)
    
    doc_options = st.multiselect("Select the documents to Search from:",e_opt,e_opt)
    st.write(":violet[Developed by MRM :purple_heart: ]")

# LOAD INDEX AND RERANKER
index = appu.load_data(modelConfig['embeddingModel'],modelConfig['llmModel'],modelConfig['temperature'],modelConfig['maxTokens'],vectorStores["directory"])
rerank = appu.load_reranker(modelConfig['rerankModel'])

# LOAD FILTERS AND PROMPTINGS
all_filters = [ ExactMatchFilter(key="doc", value=vectorStores["documents"][pdf_name]) for pdf_name in doc_options]
filters = MetadataFilters(filters=all_filters,condition=FilterCondition.OR)

context_prompt_template = promptConfig['pre_prompt_template'] + adnl_prompt

# START CHAT
if prompt := st.chat_input("Your question"): # Prompt for user input and save to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

for message in st.session_state.messages: # Display the prior chat messages
    with st.chat_message(message["role"]):
        st.write(message["content"])
       
        for j in range (int((len(message)-2)/4)):
            st.write('***************************')
            st.write(":large_orange_diamond: :orange[SOURCE] " + ":orange[{}:]".format(str(j)))
            st.write(message["Source " + str(j) + ":"])
            st.write(":violet[Document Name] :   :book:   {}".format(message["Source " + str(j) + " Document Name: "]))
            st.write(":red[Document Section] :   :mag_right:   {}".format(message["Source " + str(j) + " Document Section: "]))
            st.markdown(f'<a href="{message["Source " + str(j) + " Document Link: "]}" style="display: inline-block; padding: 12px 20px; background-color: #4CAF50; color: white; text-align: center; text-decoration: none; font-size: 16px; border-radius: 4px;">Click for Source :link: </a>',unsafe_allow_html=True)

# If last message is not from assistant, generate a new response
if st.session_state.messages[-1]["role"] != "assistant":
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            if "memory" not in st.session_state.keys(): # Initialize memory object
                st.session_state['memory'] = appu.load_summarizer_and_memory(modelConfig['llmModel'],modelConfig['summarizerMaxTokens'],modelConfig['memoryBufferMaxTokens'])

            if(chat_mode_button == 'context'):
                del st.session_state["memory"]                
                context_chat_engine = appu.load_chat_engine(chat_mode_button,index,modelConfig['llmModel'],modelConfig['temperature'],modelConfig['maxTokens'],context_prompt_template,15,rerank, filters)
                response = context_chat_engine.chat(prompt)
                message = appu.print_save_responses_sources(response,st.session_state['print_source_button'],pdfServer)
                st.session_state.messages.append(message)


            elif(chat_mode_button == 'follow up'):
                if(len(st.session_state['memory'].get()) == 0):
                    chat_engine_context = appu.load_chat_engine(chat_mode_button,index,modelConfig['llmModel'],modelConfig['temperature'],modelConfig['maxTokens'],context_prompt_template,15,rerank, filters,st.session_state['memory'])
                    response = chat_engine_context.chat(prompt)
                    message = appu.print_save_responses_sources(response,st.session_state['print_source_button'],pdfServer)
                    st.session_state.messages.append(message)

                elif(len(st.session_state['memory'].get()) != 0):
                    hist_text = appu.get_history_from_memory(st.session_state['memory'])
                    hist_prompt = """Given a chat history and the latest question which might reference context in the chat history, formulate a standalone question which can be understood without the chat history.
                    Do NOT answer the question. Just Re-formulate it :

                    """ + hist_text + """
                Question : """ + prompt
                    formulated_question = appu.get_reformulated_question_with_context(modelConfig['reformQuestionModel'],hist_prompt)
                    st.write("Re-Formulated Question : {}".format(formulated_question))
                    
                    chat_engine_context = appu.load_chat_engine(chat_mode_button,index,modelConfig['llmModel'],modelConfig['temperature'],modelConfig['maxTokens'],context_prompt_template,15,rerank, filters,st.session_state['memory'])
                    response = chat_engine_context.chat(formulated_question)
                    message = appu.print_save_responses_sources(response,st.session_state['print_source_button'],pdfServer)
                    st.session_state.messages.append(message)

             
            

