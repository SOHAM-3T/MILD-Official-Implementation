import os
from openai import OpenAI
import openai
import json
import networkx as nx
import matplotlib.pyplot as plt
import re
from collections import Counter
import ast

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")



def load_json(file_path):
    """
    Load data from a JSON file.
    
    Args:
        file_path (str): Path to the JSON file
        
    Returns:
        dict: Loaded JSON data
    """
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data


def get_gpt_answer(t_prompt):
    """
    Get answer from GPT-4o model for influence prediction.
    
    Args:
        t_prompt (str): The input prompt for the model
        
    Returns:
        str: Model's response as a string
    """
    client = OpenAI(api_key=OPENAI_API_KEY, base_url="https://openkey.cloud/v1")
    
    try:
        completion = client.chat.completions.create(
            model="gpt-4o",
            stream=False,
            messages=[
                {"role": "system", "content": "请你找出所有可能存在影响的用户对，尽可能多，结合回复时间顺序，潜在影响路径，用户影响力和活跃度，用户回复内容。注意1.在回复时间顺序中更早回复的用户不会被更晚的用户影响，2.只分析给定user id之间的影响。使用标准list格式，禁止回答任何文字，用user id组成用户对，回答格式如下：[[..,..],..]。"},
                {"role": "user", "content": t_prompt}
            ],
            temperature=0
        )
        answer = completion.choices[0].message.content
        return answer
        
    except openai.BadRequestError as e:
        print(f"Error 400: {e}")
        # Fallback: extract user sequence from prompt and create sequential pairs
        match = re.search(r'回复时间顺序:(.*?)。', t_prompt)
        if match:
            answer_t = match.group(1)
            try:
                current_list = ast.literal_eval(answer_t)
                answer = []
                for i in range(len(current_list)-1):
                    answer.append([current_list[i], current_list[i+1]])
                return str(answer)
            except (ValueError, SyntaxError):
                return "[]"
        return "[]"



def append_to_json(out_data, file_path):
    """
    Append new data to an existing JSON file.
    
    Args:
        out_data (dict): Data to append
        file_path (str): Path to the JSON file
    """
    with open(file_path, "r", encoding="utf-8") as f:
        old_data = json.load(f)
        old_data.append(out_data)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(old_data, f, ensure_ascii=False, indent=4)


def clean_and_validate_json(output):
    """
    Clean and validate JSON string from model output.
    
    Args:
        output (str): Raw output string from the model
        
    Returns:
        dict or None: Parsed JSON object or None if parsing fails
    """
    # Remove control characters
    output = re.sub(r'[\x00-\x1F\x7F]', '', output)
    # Normalize whitespace
    output = re.sub(r'\s+', ' ', output).strip()
    # Replace single quotes with double quotes
    output = output.replace("'", '"')
    # Fix unquoted keys
    output = re.sub(r'(\w+)\s*:\s*([^",{}\[\]]+)', r'"\1": "\2"', output)
    
    try:
        json_obj = json.loads(output)
        return json_obj
    except json.JSONDecodeError:
        return None


def merge_answer(predict_diffusion, answer):
    """
    Merge new influence edges from model answer into existing predictions.
    
    Args:
        predict_diffusion (list): List of existing predicted influence edges
        answer (str): Model's answer as JSON string
        
    Returns:
        list: Updated list of predicted influence edges
    """
    json_str = answer
    try:
        edges_dict = json.loads(json_str)
    except json.JSONDecodeError:
        edges_dict = clean_and_validate_json(json_str)
    
    if edges_dict:
        for edge in edges_dict:
            try:
                t_edge = [str(edge[0]), str(edge[1])]
                if t_edge not in predict_diffusion:
                    predict_diffusion.append(t_edge)
            except (IndexError, TypeError) as e:
                print(f"Error processing edge {edge}: {e}")
        return predict_diffusion
    else:
        return predict_diffusion


    

def save_json(out_data, file_path):
    """
    Save data to a JSON file.
    
    Args:
        out_data (dict): Data to save
        file_path (str): Path to the output JSON file
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(out_data, file, ensure_ascii=False, indent=4)

def get_accuracy(predict_diffusion, gt):
    """
    Calculate accuracy of predicted influence edges against ground truth.
    
    Args:
        predict_diffusion (list): List of predicted influence edges
        gt (list): List of ground truth influence edges
        
    Returns:
        float or None: Accuracy score or None if no ground truth
    """
    if len(gt) == 0:
        return None
    
    num_correct = 0
    for edge in gt:
        if edge in predict_diffusion:
            num_correct += 1
    
    accuracy = num_correct / len(gt)
    return accuracy


def main():
    """
    Main function to evaluate prompt-based influence prediction.
    
    This function loads prompts and ground truth data, processes each cascade
    through the GPT model, and calculates accuracy metrics.
    """
    # Configuration - file paths
    prompt_path = 'dataset/News/prompt/our_path_w_all.json'
    gt_path = "dataset/News/gt.json"
    output_file = 'dataset/News/final_cascade_w_biasatt.json'
    
    # Load data
    print("Loading data...")
    prompt = load_json(prompt_path)
    ground_truth = load_json(gt_path)
    
    print(f"Loaded {len(prompt)} prompt entries")
    
    # Initialize tracking variables
    accuracies = []
    processed_count = 0
    
    # Process each cascade
    for j in range(len(prompt)):
        # Check if cascade matches between prompt and ground truth
        if prompt[j]["cascade"] == ground_truth[j]["cascade"] and ground_truth[j]["gt"]:
            print(f"Processing cascade {j}")
            
            # Initialize result dictionary
            result_dict = {
                "cascade": ground_truth[j]["cascade"],
                "timestamp": ground_truth[j]["timestamp"],
                "prompt": [],
                "bias_att": [],
                "gt": ground_truth[j]["gt"]
            }
            
            cascade_prompt = prompt[j]["prompt"]
            gt = ground_truth[j]["gt"]
            predict_diffusion = []
            
            # Process each prompt in the cascade
            for i, prompt_data in enumerate(cascade_prompt):
                t_prompt = prompt_data["input"]
                answer = get_gpt_answer(t_prompt)
                
                if answer:
                    # Merge new predictions
                    predict_diffusion = merge_answer(predict_diffusion, answer)
                    
                    # Store prompt and response
                    prompt_result = {
                        "input": t_prompt,
                        "output": answer
                    }
                    result_dict["prompt"].append(prompt_result)
            
            # Store final predictions
            result_dict["bias_att"] = predict_diffusion
            
            # Save individual result
            append_to_json(result_dict, output_file)
            
            # Calculate and store accuracy
            accuracy = get_accuracy(predict_diffusion, gt)
            if accuracy is not None:
                print(f"Cascade {j} accuracy: {accuracy:.4f}")
                accuracies.append(accuracy)
                processed_count += 1
        else:
            print(f"Dataset mismatch at index {j} - skipping")
    
    # Print final results
    print(f"\nProcessed {processed_count} cascades")
    print(f"Total accuracy entries: {len(accuracies)}")
    
    if accuracies:
        overall_accuracy = sum(accuracies) / len(accuracies)
        print(f"Overall accuracy: {overall_accuracy:.4f}")
    else:
        print("No valid accuracy measurements obtained")


if __name__ == "__main__":
    main()


