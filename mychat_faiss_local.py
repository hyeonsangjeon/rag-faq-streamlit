import streamlit as st
import sys
import json
import boto3
import numpy as np
from util.inferUtil import Prompter
from typing import Any, Dict, List, Optional
from langchain.embeddings import SagemakerEndpointEmbeddings
from langchain.llms.sagemaker_endpoint import LLMContentHandler, SagemakerEndpoint
from langchain.embeddings.sagemaker_endpoint import EmbeddingsContentHandler

from util.streamlitUtil import KoSimCSERobertaContentHandler, KullmContentHandler, SagemakerEndpointEmbeddingsJumpStart, KoSimCSERobertaContentHandler
from langchain import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from streamlit_chat import message
from langchain.indexes import VectorstoreIndexCreator
from langchain.vectorstores import Chroma, AtlasDB, FAISS
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
import csv
import os

# AWS Setting
llm_endpoint_name = "Kullm-polyglot-12-8b-v2-2023-07-25-09-00-53"
embvec_endpoint_name= "KoSimCSE-roberta-2023-07-26-10-42-42"
aws_region = 'us-east-1' #boto3.Session().region_name

faiss_k =3


# Kullum LLM 파라미터 설정
params = {
      'do_sample': False,
      'max_new_tokens': 512, #128
      'temperature': 1.0,  # 0.5 ~ 1.0 default = 1.0 높으면 랜덤하게 자유도. 다음 생성 문장 토큰의 자유도
      'top_k': 0,
      'top_p': 0.9,
      'return_full_text': False,
      'repetition_penalty': 1.1,
      'presence_penalty': None,
      'eos_token_id': 2
}



def load_chain(llm_endpoint_name):
    # KULLUM LLM 로드
    LLMTextContentHandler = KullmContentHandler()
    endpoint_name_text = llm_endpoint_name
    seperator = "||SPEPERATOR||"

    llm_text = SagemakerEndpoint(
        endpoint_name=endpoint_name_text,
        region_name=aws_region,
        model_kwargs=params,
        content_handler=LLMTextContentHandler,
    )
    prompt_template = ''.join(["{context}", seperator, "{question}"])

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(llm=llm_text, chain_type="stuff", prompt=PROMPT, verbose=True)
    return chain


##################################################################################################
# FAISS VectorStore
##################################################################################################
def load_emb_vec(embvec_endpoint_name):
    LLMEmbHandler = KoSimCSERobertaContentHandler()
    emb_vec = SagemakerEndpointEmbeddingsJumpStart(
        endpoint_name=embvec_endpoint_name,
        region_name=aws_region,
        content_handler=LLMEmbHandler,
    )
    return emb_vec


def filter_and_remove_score(res, cutoff_score=200, variance=1.3):
    # Get the lowest score
    lowest_score = min(score for doc, score in res)
    print('lowest_score : ', lowest_score)
    # If the lowest score is over 200, return an empty list
    if lowest_score > cutoff_score:
        return []
    # Calculate the upper bound for scores
    upper_bound = lowest_score * variance

    # Filter the list and remove the score
    res = [doc for doc, score in res if score <= upper_bound]

    return res

def get_similiar_docs(query, k=1, fetch_k=300, score=True, bank="신한은행"):
    if score:
        similar_docs = index_.similarity_search_with_score(query, k=k, fetch_k=fetch_k, filter=dict(source=bank))
        pretty_print_documents(similar_docs)
        similar_docs = filter_and_remove_score(similar_docs)
        print("=======")
        pretty_print_documents2(similar_docs)
    else:
        similar_docs = index_.similarity_search( query, k=k, fetch_k=fetch_k, filter=dict(source=bank))
    return similar_docs


# 임베딩 벡터 로드
emb_vec = load_emb_vec(embvec_endpoint_name)

# LLM 로드
chain = load_chain(llm_endpoint_name)

# Read Faiss Searching Indexer
script_dir = os.path.dirname(os.path.abspath(__file__))# Get the directory of the current script
index_path = os.path.join(script_dir, "indexer", "fsi_faq_indexer_ko")# Construct the file path relative to the script directory
index_ = FAISS.load_local(index_path, emb_vec)


##################################################################################################
def pretty_print_documents(response):
    for doc, score in response:
        print(f'\nScore: {score}')
        print(f'Document Number: {doc.metadata["row"]}')
        print(f'Source: {doc.metadata["source"]}')

        # Split the page content into lines
        lines = doc.page_content.split("\n")

        # Extract and print each piece of information if it exists
        for line in lines:
            split_line = line.split(": ")
            if len(split_line) > 1:
                print(f'{split_line[0]}: {split_line[1]}')

        print('-' * 50)


def pretty_print_documents2(documents):
    for doc in documents:
        print(f'Document Number: {doc.metadata["row"]}')
        print(f'Source: {doc.metadata["source"]}')

        # Split the page content into lines
        lines = doc.page_content.split("\n")

        # Extract and print each piece of information if it exists
        for line in lines:
            split_line = line.split(": ")
            if len(split_line) > 1:
                print(f'{split_line[0]}: {split_line[1]}')
        print('-' * 50)


def get_answer(query):
    k = 3
    search_query = query
    llm_query = '고객 서비스 센터 직원처럼, '+query+' 카테고리에 대한 Information을 찾아서 설명해주세요.'
    similar_docs = get_similiar_docs(search_query, k=k, bank='신한은행')
    if not similar_docs:
        llm_query = query
    print(similar_docs)
    answer = chain.run(input_documents=similar_docs, question=llm_query)
    return answer

# From here down is all the StreamLit UI.
st.set_page_config(page_title="FSI RAG FAQ Demo VectorStore Mode", page_icon=":robot:")
st.header("FSI RAG FAQ LangChain Demo - VectorStore Mode hsjeon")







def get_text():
    input_text = st.text_input("You: ", "", key="input")
    return input_text

# 사용자로부터 입력을 받습니다.
user_input = get_text()

if "generated" not in st.session_state:
    st.session_state["generated"] = []

if "past" not in st.session_state:
    st.session_state["past"] = []

# 사용자가 입력을 제공했는지 확인합니다.
if user_input:
    output = get_answer(user_input)
    print("OUTPUT : ", output)
    st.session_state.past.append(user_input)
    st.session_state.generated.append(output)



if st.session_state["generated"]:

    for i in range(len(st.session_state["generated"]) - 1, -1, -1):
        message(st.session_state["generated"][i], key=str(i))
        message(st.session_state["past"][i], is_user=True, key=str(i) + "_user")