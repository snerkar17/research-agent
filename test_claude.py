from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic


## dotenv is the only lirbary that can read the env file and load to my comptuer's environment variables  
load_dotenv()
llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")
response = llm.invoke("What is spaced repetition?")
print(response.content)