from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

sys_msg =  (
    "You are a viral twitter influencer grading a tweet." 
    "Generate critique and recommendations for the user's tweet." 
    "Always provide detailed recommendations, including requests for length, virality, style, etc."
)
promt_msg = (
    "You are a twitter techie influencer assistant tasked with writing excellent twitter posts."
    "Generate the best twitter post possible for the user's request."
    "If the user provides critique, respond with a revised version of your previous attempts."
)

reflection_prompt = ChatPromptTemplate.from_messages([(
    "system", sys_msg), MessagesPlaceholder(variable_name="messages"),])

generation_prompt = ChatPromptTemplate.from_messages([(
    "system", promt_msg), MessagesPlaceholder(variable_name="messages"),])

llm_chatgpt = ChatOpenAI()
generate_chain = generation_prompt | llm_chatgpt
reflect_chain = reflection_prompt | llm_chatgpt
