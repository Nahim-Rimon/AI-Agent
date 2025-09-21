import os
from dotenv import load_dotenv
load_dotenv()

from langchain.agents import AgentExecutor, Tool, create_openai_functions_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI


# Initialize Gemini 2.5 Flash model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GOOGLE_API_KEY"),
)

# Define a simple tool
def greet_tool(name: str) -> str:
    return f"Hello, {name}! Welcome to the LangChain agent demo."

# Wrap the function as a LangChain Tool
greet = Tool(
    name="greeting_tool",
    func=greet_tool,
    description="Greets a user with their name."
)

# Create a chat prompt template for OpenAI functions agent
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful agent. You have access to tools to help answer questions."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

# Create the agent
agent = create_openai_functions_agent(llm, [greet], prompt)

# Create the agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[greet],
    verbose=True
)

# Run a minimal task
result = agent_executor.invoke({"input": "how to study math for data science?"})
print("Agent Output:", result["output"])
