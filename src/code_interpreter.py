import os
import subprocess
import tempfile
import re
from src.llm_factory import get_llm, format_chat_prompt

class CodeInterpreter:
    """Autonomous Code Execution for analyzing CSV datasets."""
    
    def __init__(self, output_dir=None):
        self.output_dir = output_dir or tempfile.mkdtemp(prefix='interpreter_out_')
        os.makedirs(self.output_dir, exist_ok=True)
        
    def analyze_csv(self, csv_path: str, topic: str):
        """Generates and executes Python code to analyze a CSV file."""
        print(f"\n[Code Interpreter] Analyzing dataset: {csv_path}")
        
        # 1. Read headers of CSV to give context to LLM
        try:
            import pandas as pd
            df = pd.read_csv(csv_path, nrows=5)
            headers = ", ".join(df.columns)
            sample_data = df.head(2).to_string()
        except ImportError:
            print("[Code Interpreter] Error: pandas is not installed. Run 'pip install pandas'.")
            return None, "Missing dependency: pandas"
        except Exception as e:
            print(f"[Code Interpreter] Failed to read CSV: {e}")
            return None, str(e)
            
        # 2. Prompt LLM to write code
        system_msg = "You are an expert Python data scientist. Output ONLY pure, valid Python code. Do not include markdown backticks (```) or any explanations."
        
        plot_path = os.path.join(self.output_dir, "analysis_plot.png").replace('\\', '/')
        
        user_msg = f"""
Write a Python script using pandas and matplotlib to analyze a dataset related to: '{topic}'.
The CSV file path is: '{csv_path.replace('\\', '/')}'
The headers are: {headers}
Sample data:
{sample_data}

Instructions:
1. Load the CSV using pandas.
2. Generate an insightful statistical visualization (e.g., correlation heatmap, bar chart, or scatter plot) based on the numerical columns.
3. Save the plot to EXACTLY this path: '{plot_path}'
4. Print a 2-sentence summary of the statistical trends found in the data.

ONLY output pure Python code. No backticks. No markdown.
"""
        llm = get_llm()
        if not llm: 
            return None, "LLM not available for code execution."
        
        print("[Code Interpreter] Prompting LLM to write analysis script...")
        prompt = format_chat_prompt(system_msg, user_msg)
        code_response = llm(prompt)
        
        # Clean the code (remove backticks if LLM disobeyed)
        code = code_response.replace("```python", "").replace("```", "").strip()
        
        # Ensure imports exist
        if "import pandas as pd" not in code:
            code = "import pandas as pd\n" + code
        if "import matplotlib.pyplot as plt" not in code:
            code = "import matplotlib.pyplot as plt\n" + code
            
        # 3. Execute the code safely in a Docker Sandbox
        script_path = os.path.join(self.output_dir, "generated_script.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(code)
            
        print("[Code Interpreter] Executing LLM-generated script in secure Docker sandbox...")
        try:
            # Mount the output directory to /app in the container
            host_dir = os.path.abspath(self.output_dir).replace('\\', '/')
            
            docker_cmd = [
                "docker", "run", "--rm",
                "--network", "none", # Block internet access
                "--memory", "1g",    # Max 1GB RAM
                "--cpus", "1.0",     # Max 1 CPU core
                "-v", f"{host_dir}:/app",
                "-w", "/app",
                "python:3.10-slim",
                "sh", "-c", "pip install pandas matplotlib > /dev/null 2>&1 && python generated_script.py"
            ]
            
            result = subprocess.run(
                docker_cmd, 
                capture_output=True, 
                text=True, 
                timeout=45 # 45 sec timeout (includes pip install time)
            )
            
            output_text = result.stdout.strip()
            if result.returncode != 0:
                print(f"[Code Interpreter] Code execution error:\n{result.stderr}")
                return None, f"Code failed to execute: {result.stderr[:200]}"
                
            # Check if plot was generated
            generated_plot = plot_path if os.path.exists(plot_path) else None
            
            if generated_plot:
                print("[Code Interpreter] Successfully generated statistical plot!")
            else:
                print("[Code Interpreter] Script ran but no plot was saved.")
                
            return generated_plot, output_text
            
        except subprocess.TimeoutExpired:
            print("[Code Interpreter] Code execution timed out (exceeded 45s container limit).")
            return None, "Code execution timed out after 45 seconds. Killed container."
        except FileNotFoundError:
            print("[Code Interpreter] ERROR: Docker is not installed or not running on the host!")
            return None, "Host lacks Docker infrastructure for secure sandboxing."
        except Exception as e:
            print(f"[Code Interpreter] Execution failed: {e}")
            return None, str(e)
