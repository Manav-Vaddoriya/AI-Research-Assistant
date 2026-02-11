import time
from groq import Groq
from typing import Optional, Dict, Any, List
import json
from config import config

class GroqClient:
    def __init__(self):
        self.client = Groq(api_key=config.GROQ_API_KEY)
        self.tokens_used = 0
        self.calls = 0
    
    def complete(
            self,
            prompt: str,
            system_prompt: str = None,
            model = None,
            json_mode = False,
            temperature: float = 0.1,
            max_tokens: int = 2048,
    ):
        # select the model
        model = model or config.FAST_MODEL

        # prepare the input text to model
        msgs = []
        if system_prompt:
            msgs.append({'role':'system','content':system_prompt})
        msgs.append({'role':'user','content':prompt})

        # fix the API parameters
        params = {
            'model':model,
            'temperature':temperature,
            'max_tokens':max_tokens,
            'messages':msgs
        }

        if json_mode:
            params['response_format'] = {'type':'json_object'}

        # measure the latency
        start_time = time.time()
        response = self.client.chat.completions.create(
            **params
        )
        latency = time.time() - start_time

        # extract content
        content = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else 0

        self.tokens_used += tokens_used
        self.calls += 1

        return {
            'content':content,
            'latency':latency,
            'model':model,
            'tokens_used':tokens_used
        }
    
    def complete_json(
        self,
        prompt: str,
        system_prompt: str = None,
        model = None,
        json_mode = False,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ):
        output = self.complete(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            json_mode=True,
            temperature=temperature,
            max_tokens=max_tokens
        )

        try:
            parsed = json.loads(output['content'])
            output['parsed'] = parsed
        except json.JSONDecodeError:
            # Try to extract JSON from the response
            content = output["content"]
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                try:
                    parsed = json.loads(content[start:end])
                    output["parsed"] = parsed
                except json.JSONDecodeError:
                    output["parsed"] = None
                    output["parse_error"] = "Failed to parse JSON response"
            else:
                output["parsed"] = None
                output["parse_error"] = "No JSON found in response"
        
        return output

    def statistics(self):
        return {
            'tokens_used' : self.tokens_used,
            'calls' : self.calls
        }

    def reset_statistics(self):
        self.tokens_used = 0
        self.calls = 0

groq_client = GroqClient()