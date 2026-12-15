from openai import OpenAI, AzureOpenAI
import os, time, json, re
import httpx

def format_messages(messages, variables={}):
    last_user_msg = [msg for msg in messages if msg["role"] == "user"][-1]

    for k, v in variables.items():
        key_string = f"[[{k}]]"
        if key_string not in last_user_msg["content"]:
            print(f"[prompt] Key {k} not found in prompt; effectively ignored")
        assert type(v) == str, f"[prompt] Variable {k} is not a string"
        last_user_msg["content"] = last_user_msg["content"].replace(key_string, v)

    # find all the keys that are still in the prompt using regex [[STR]] where STR is alnum witout space
    keys_still_in_prompt = re.findall(r"\[\[([^\]]+)\]\]", last_user_msg["content"])
    if len(keys_still_in_prompt) > 0:
        print(f"[prompt] The following keys were not replaced: {keys_still_in_prompt}")

    return messages

class OpenAI_Model:
    def __init__(self):
        if "AZURE_OPENAI_API_KEY" in os.environ and "AZURE_OPENAI_ENDPOINT" in os.environ:
            self.client = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"], azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], api_version="2024-10-01-preview")
        else:
            assert "OPENAI_API_KEY" in os.environ
            # OPENAI_SKIP_TLS_VERIFY=1: escape hatch for relay endpoints with expired TLS certificates
            http_client = httpx.Client(verify=False) if os.environ.get("OPENAI_SKIP_TLS_VERIFY") == "1" else None
            self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], http_client=http_client)
        # Open-weight models served via vLLM OpenAI-compatible endpoints.
        # LOCAL_LLM_ROUTES maps served model name -> base_url for per-model endpoints;
        # LOCAL_LLM_BASE_URL is the fallback for any non-OpenAI model name.
        self.local_client = None
        if "LOCAL_LLM_BASE_URL" in os.environ:
            self.local_client = OpenAI(base_url=os.environ["LOCAL_LLM_BASE_URL"], api_key=os.environ.get("LOCAL_LLM_API_KEY", "EMPTY"))
        self.local_routes = {}
        if "LOCAL_LLM_ROUTES" in os.environ:
            routes = json.loads(os.environ["LOCAL_LLM_ROUTES"])
            self.local_routes = {name: OpenAI(base_url=url, api_key=os.environ.get("LOCAL_LLM_API_KEY", "EMPTY")) for name, url in routes.items()}
        # Second provider: claude-* via chat completions, gpt-5.x via Responses API.
        self.packy_claude = None
        self.packy_openai = None
        self.packy_grok = None
        if "PACKY_BASE_URL" in os.environ:
            if "PACKY_CLAUDE_API_KEY" in os.environ:
                self.packy_claude = OpenAI(base_url=os.environ["PACKY_BASE_URL"], api_key=os.environ["PACKY_CLAUDE_API_KEY"])
            if "PACKY_OPENAI_API_KEY" in os.environ:
                self.packy_openai = OpenAI(base_url=os.environ["PACKY_BASE_URL"], api_key=os.environ["PACKY_OPENAI_API_KEY"])
            if "PACKY_GROK_API_KEY" in os.environ:
                self.packy_grok = OpenAI(base_url=os.environ["PACKY_BASE_URL"], api_key=os.environ["PACKY_GROK_API_KEY"])
        # openkey provider: model names prefixed "openkey-" route here with the prefix stripped
        self.openkey_client = None
        if "OPENKEY_API_KEY" in os.environ and "OPENKEY_BASE_URL" in os.environ:
            self.openkey_client = OpenAI(base_url=os.environ["OPENKEY_BASE_URL"], api_key=os.environ["OPENKEY_API_KEY"])

    def _uses_responses_api(self, model):
        # this provider serves the gpt-5.x family only through the Responses API
        return self.packy_openai is not None and model.startswith("gpt-5.")

    def _client_for(self, model):
        if model in self.local_routes:
            return self.local_routes[model]
        if model.startswith("claude") and self.packy_claude is not None:
            return self.packy_claude
        if model.startswith("grok") and self.packy_grok is not None:
            return self.packy_grok
        if self._uses_responses_api(model):
            return self.packy_openai
        is_openai = model.startswith(("gpt-", "o1", "o3", "o4", "ft:", "chatgpt"))
        if self.local_client is not None and not is_openai:
            return self.local_client
        return self.client

    def cost_calculator(self, model, usage, is_batch_model=False):
        is_finetuned, base_model = False, model
        if model.startswith("ft:gpt"):
            is_finetuned = True
            base_model = model.split(":")[1]

        prompt_tokens = usage['prompt_tokens']
        if usage.get('prompt_tokens_details'):
            prompt_tokens_cached = usage['prompt_tokens_details'].get('cached_tokens', 0)
        else:
            prompt_tokens_cached = 0
        prompt_tokens_non_cached = prompt_tokens - prompt_tokens_cached

        completion_tokens = usage['completion_tokens']
        if base_model.startswith("gpt-4o-mini"):
            if is_finetuned:
                inp_token_cost, out_token_cost = 0.0003, 0.00015
            else:
                inp_token_cost, out_token_cost = 0.00015, 0.0006
        elif base_model.startswith("gpt-4o"):
            if is_finetuned:
                inp_token_cost, out_token_cost = 0.00375, 0.015
            else:
                inp_token_cost, out_token_cost = 0.0025, 0.01
        elif base_model.startswith("gpt-3.5-turbo"):
            inp_token_cost, out_token_cost = 0.0005, 0.0015
        elif base_model.startswith("o1-mini"):
            inp_token_cost, out_token_cost = 0.003, 0.012
        elif base_model.startswith("gpt-4.5-preview"):
            inp_token_cost, out_token_cost = 0.075, 0.150
        elif base_model.startswith("o1-preview") or base_model == "o1":
            inp_token_cost, out_token_cost = 0.015, 0.06
        elif base_model.startswith("claude-sonnet"):
            inp_token_cost, out_token_cost = 0.003, 0.015
        elif base_model.startswith("claude-opus"):
            inp_token_cost, out_token_cost = 0.005, 0.025
        elif base_model.startswith("claude-haiku"):
            inp_token_cost, out_token_cost = 0.001, 0.005
        else:
            # Locally-served open-weight models: no per-token cost.
            inp_token_cost, out_token_cost = 0.0, 0.0

        cache_discount = 0.5 # cached tokens are half the price
        batch_discount = 0.5 # batch API is half the price
        total_usd = ((prompt_tokens_non_cached + prompt_tokens_cached * cache_discount) / 1000) * inp_token_cost + (completion_tokens / 1000) * out_token_cost
        if is_batch_model:
            total_usd *= batch_discount

        return total_usd

    def generate(self, messages, model="gpt-4o-mini", timeout=None, max_retries=3, temperature=1.0, is_json=False, return_metadata=False, max_tokens=None, variables={}):
        if timeout is None:
            # long-generation (reasoning) models need far more than the old 30s default
            is_reasoning = any(tag in model.lower() for tag in ("o1", "o3", "deepseek-r1", "r1-distill", "gpt-5", "grok"))
            timeout = int(os.environ.get("LLM_TIMEOUT_REASONING", "900")) if is_reasoning else int(os.environ.get("LLM_TIMEOUT", "120"))
        kwargs = {}
        if is_json:
            kwargs["response_format"] = { "type": "json_object" }
        N = 0

        messages = format_messages(messages, variables)

        # o1- models do not support system message. If the first message is a system message, and the second message is a user message, then prepend the user message with the system message.
        # claude-* via this provider: the endpoint silently drops system messages (verified in fidelity checks), so merge them into the first user turn the same way.
        if (model.startswith("o1") or model.startswith("claude")) and len(messages) > 1 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
            system_message = messages[0]["content"]
            messages[1]["content"] = f"System Message: {system_message}\n{messages[1]['content']}"
            messages = messages[1:]

        api_model = model
        if model.startswith("openkey-") and self.openkey_client is not None:
            api_model = model[len("openkey-"):]
            client = self.openkey_client
        else:
            client = self._client_for(model)

        if self._uses_responses_api(model):
            # gpt-5.x on this provider speaks only the Responses API. Reasoning models there
            # reject temperature, and we keep JSON-mode judges on chat-completions models.
            assert not is_json, f"JSON mode not supported for Responses-API model {model}; use a chat-completions judge"
            while True:
                try:
                    response = client.responses.create(model=model, input=messages, timeout=timeout, max_output_tokens=max_tokens)
                    break
                except:
                    N += 1
                    if N >= max_retries:
                        raise Exception(f"Failed to get response from Responses API for {model}")
                    time.sleep(4)
            response_text = response.output_text
            usage = response.usage
            prompt_tokens_cached = 0
            try:
                prompt_tokens_cached = usage.input_tokens_details.cached_tokens or 0
            except Exception:
                pass
            if not return_metadata:
                return response_text
            return {"message": response_text, "total_tokens": usage.total_tokens, "prompt_tokens": usage.input_tokens,
                    "prompt_tokens_cached": prompt_tokens_cached, "completion_tokens": usage.output_tokens, "total_usd": 0.0}

        while True:
            try:
                response = client.chat.completions.create(model=api_model, messages=messages, timeout=timeout, max_completion_tokens=max_tokens, temperature=temperature, **kwargs)
                break
            except:
                N += 1
                if N >= max_retries:
                    raise Exception("Failed to get response from OpenAI")
                else:
                    time.sleep(4)

        response = response.to_dict()
        usage = response['usage']
        response_text = response["choices"][0]["message"]["content"]
        # grok via this provider returns raw <think>...</think> blocks inline; strip them so
        # reasoning text never enters conversation history or answer extraction.
        if model.startswith("grok") and response_text:
            response_text = re.sub(r"<think>.*?</think>\s*", "", response_text, flags=re.DOTALL)
        total_usd = self.cost_calculator(api_model, usage)
        prompt_tokens_cached = 0
        if usage.get('prompt_tokens_details'):
            prompt_tokens_cached = usage['prompt_tokens_details'].get('cached_tokens', 0)

        if not return_metadata:
            return response_text
        return {"message": response_text, "total_tokens": usage['total_tokens'], "prompt_tokens": usage['prompt_tokens'], "prompt_tokens_cached": prompt_tokens_cached, "completion_tokens": usage['completion_tokens'], "total_usd": total_usd}

    def generate_json(self, messages, model="gpt-4o-mini", **kwargs):
        response = self.generate(messages, model, is_json=True, **kwargs)
        response["message"] = json.loads(response["message"])
        return response


model = OpenAI_Model()
generate = model.generate
generate_json = model.generate_json





if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "Humor is a way to make people laugh. Tell me a joke about UC Berkeley."},
        {"role": "assistant", "content": '{"joke": '}
    ]

    model = "gpt-4o"
    response = generate(messages, model=model, return_metadata=True)
    
    print(response)

    # batch_id = client.generate_w_delay(messages, model="gpt-4o-mini")
    # print(batch_id)
