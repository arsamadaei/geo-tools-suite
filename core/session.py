#installing dependencies 
try:
    from dotenv import load_dotenv
    import os
    import random
    from tqdm.auto import tqdm

except:
    import subprocess
    import sys

    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-dotenv", "tqdm"])
    from dotenv import load_dotenv
    import os
    import random
    from tqdm.auto import tqdm

    import tomllib
    import matplotlib.pyplot as plt
    import numpy as np


class Prompt_session:
    def __init__(self, prompts, failure_rate, prescript, postscript, locations, prompt_template=None, validate_fn=None, save_fn=None, session_id_fn=None, retry_prompt_template=None, progress_wrapper=None):
        self.prompts = prompts
        self.failure_rate = failure_rate
        self.prescript = prescript
        self.postscript = postscript
        self.locations = locations
        self.prompt_template = prompt_template
        self.retry_prompt_template = retry_prompt_template
        self.trials = int(os.getenv("TRIALS"))
        self.response = None
        self.prompt = None
        self.validate_fn = validate_fn or (lambda response: True)
        self.save_fn = save_fn or (lambda **kwargs: None)
        self.session_id_fn = session_id_fn or (lambda: None)
        self.progress_wrapper = progress_wrapper or (lambda iterable, **kwargs: iterable)
        self.session_id = None
        self.location = None

    def log_outputs(self):
        with open("ranking_test_log.txt", "a", encoding="utf-8") as log_file:
            log_file.write(f"Prompt: {getattr(self, 'prompt', '')}\n")
            log_file.write(f"Response:\n{self.response}\n")
            log_file.write(f"Failure Rate: {self.failure_rate} tries to get a valid response\n")
            log_file.write("=" * 50 + "\n")

    def generate_prompt(self, p) -> tuple[str, str]:
        """
        Generates a prompt by randomly selecting a prescript, postscript, and location,
        and combining them with the main prompt.
        Returns (prompt_string, location_string).
        """
        location = random.choice(self.locations)
        if self.prompt_template:
            prompt = self.prompt_template.format(
                prescript=random.choice(self.prescript),
                prompt=p,
                postscript=random.choice(self.postscript),
                location=location,
            )
        else:
            prompt = (
                f"{random.choice(self.prescript)} {p} {random.choice(self.postscript)} "
                f"{location}"
            )
        self.prompt = prompt
        self.location = location
        return prompt, location

    def get_response(self, model=None, _prompt="", _preprompt="", _postprompt="") -> None:
        """
        Returns response from target LLM.
        This function must be overridden to get a response from the target LLM.

        when overriding, ensure the function sets self.response to the response obtained from the LLM.

        The following are required arguments to include:
        **_prompt**: The main prompt to be sent to the LLM.
        **_preprompt**: A string to be included before the main prompt.
        **_postprompt**: A string to be included after the main prompt.

        The following are optional arguments to include:
        **model**: The LLM model to query.
        """

        raise NotImplementedError("Provider subclasses must implement get_response()")



    def validate_and_log_response(self, retry_count=0):
        max_retries = int(os.getenv("MAX_RETRIES", 3))
        if not self.validate_fn(self.response):
            if retry_count < max_retries:
                tqdm.write(f"Invalid response format. Retrying (attempt {retry_count + 1}/{max_retries})...")
                self.failure_rate += 1
                retry_prompt = self.retry_prompt_template or (
                    "\n\nThe previous response was not in the expected format. "
                    "Please provide a valid response."
                )
                self.response = self.get_response(
                    _prompt=self.response,
                    _postprompt=retry_prompt,
                )
                self.validate_and_log_response(retry_count + 1)
            else:
                tqdm.write("Max retries reached. Skipping this trial.")
                self.failure_rate += 1
        else:
            self.log_outputs()

    def run_session(self, model=None, progress_callback=None):
        tqdm.write(f"\n--- Running Session with {model}, and {self.trials} trials ---")
        self.session_id = self.session_id_fn()

        prompts_and_locations = [self.generate_prompt(p) for p in self.prompts]
        total_steps = len(prompts_and_locations) * self.trials
        if total_steps == 0:
            return

        if progress_callback is None:
            iterator = self.progress_wrapper(range(total_steps), desc="Session progress", leave=False)
        else:
            iterator = range(total_steps)

        for step in iterator:
            prompt_index = step // self.trials
            trial_number = (step % self.trials) + 1
            prompt, location = prompts_and_locations[prompt_index]

            tqdm.write(f"\n--- Prompt {prompt} Trial #{trial_number}, {self.failure_rate} failed responses so far ---")
            # Update state for any internal calls that might use self.location
            self.location = location
            self.prompt = prompt

            self.response = self.get_response(_prompt=prompt)
            self.validate_and_log_response()
            self.save_fn(
                prompt=prompt,
                location=location,
                trial_number=trial_number,
                response=self.response,
                failure_rate=self.failure_rate,
                provider=self.__class__.__name__,
                session_id=self.session_id,
            )

            if progress_callback is not None:
                progress_callback()
