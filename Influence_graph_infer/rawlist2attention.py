import ast
import json
import re


def fix_string(s):
    """
    Preprocess a raw string that should contain a list of edge pairs.
    - Removes common noise tokens (null/none/error)
    - Extracts the first occurrence of a nested list pattern [[...]]
    - Fixes common punctuation issues
    - Returns a sanitized string representation of the list, or "" if invalid
    """
    if "null" in s:
        s=s.replace("null", '')
    elif "none" in s:
        s=s.replace("none", '')
    elif "error" in s:
        s=s.replace("error", '')

    match = re.search(r'(\[\[.*?\]\])', s)

    if "true" in s or "false" in s:
        match=""


    if match:
        temps = match.group(1)
        temps = temps.replace(',,',',')
        temps = temps.replace('[,', '[None,').replace(',]', ', None]')

    else:
        temps=""
    return temps

def filter_numeric_sublists(input_list):
    """
    Keep only sublists where all elements are numeric strings.
    """
    filtered_list = []
    
    for sublist in input_list:
        if all(element.isdigit() for element in sublist):
            filtered_list.append(sublist)
    
    return filtered_list


def convert_and_merge_lists(string_list):
    """
    Convert a list of raw strings into a merged, unique list of integer pairs.
    Steps:
    - Sanitize each string via fix_string
    - Parse into lists safely via ast.literal_eval
    - Filter out invalid entries containing None/empty
    - Coerce numeric strings to integers, fallback by filtering numeric sublists
    - Deduplicate while preserving insertion order
    """
    # Initialize an empty set for unique elements and an empty list for the merged result
    unique_elements = set()
    merged_list = []

    for s in string_list:
        # Safely convert the string representation to a list
        s=fix_string(s)
        if s=="":
            continue
        
        # Debug visibility for problematic cases can be enabled if needed
        # print(s)
        current_list = ast.literal_eval(s)
        for sublist in current_list:
            # Use a tuple to represent the sublist for uniqueness
            if None in sublist or '' in sublist:
                continue
            try:
                # Try to convert to int if possible
                sublist_as_strings = [int(element) for element in sublist]
            except ValueError:
                # If conversion fails, keep it as a string
                filtered_str = filter_numeric_sublists(sublist)
                sublist_as_strings = [int(element) for element in filtered_str]
            sublist_tuple = tuple(sublist_as_strings)
            if sublist_tuple not in unique_elements:
                unique_elements.add(sublist_tuple)
                merged_list.append(sublist_as_strings)

    return merged_list

def filter_sublists(Y, X):
    """
    Filter sublists Y, keeping only those where all elements are in X.
    """
    filtered_Y = []

    for sublist in Y:
        # Check if all elements in the sublist are in X
        if all(element in X for element in sublist):
            filtered_Y.append(sublist)

    return filtered_Y


def data_to_json(out_data, file_path):
    """
    Save data to a JSON file with UTF-8 encoding and pretty formatting.
    """
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(out_data, file, ensure_ascii=False, indent=4)

def main():
    """
    Read raw list outputs, clean and merge into attention edge lists, then save.
    """
    input_path = "dataset/News/final_cascade_w_biasatt.json"
    output_path = 'dataset/News/cascade_w_biasatt.json'

    with open(input_path, 'r', encoding='utf-8') as json_file:
        data = json.load(json_file)

    print("Loading data...")

    Dic=[]
    for d in data:
        dic={}
        merged_list = convert_and_merge_lists(d["response"])
        filtered_list = filter_sublists(merged_list, d["cascade"])
        dic["cascade"]=d["cascade"]
        dic["timestamp"]=d["timestamp"]
        dic["bias_att"]=filtered_list
        Dic.append(dic)

    data_to_json(Dic, output_path)


if __name__ == '__main__':
    main()