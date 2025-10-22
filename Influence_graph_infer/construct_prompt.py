import pandas as pd
import numpy as np
import pickle
import os
import networkx as nx
import re

import json

from textrank4zh import TextRank4Keyword, TextRank4Sentence





def create_DAG(filename1, filename2):
    DAG = nx.DiGraph()
    # i = 0
    with open(filename1, 'r') as file:
        for line in file:
            start_node, end_node = line.strip().split('/t')
            DAG.add_edge(end_node, start_node)
    with open(filename2, 'r') as file:
        for line in file:
            start_node, end_node,_ = line.strip().split('/t')
            if start_node=='user1':
                continue
            DAG.add_edge(start_node, end_node)
            DAG.add_edge(end_node, start_node)
    return DAG


def bfs_single_source_paths(G, start_node):
    all_edge=[]
    try:
        paths = []
        shortest_paths = nx.single_source_shortest_path(G, start_node)
        print(len(G.edges))
        if len(shortest_paths)>20:
            for target, path in shortest_paths.items():
                if len(path) >=3:
                    all_edge.extend(path)
                    paths.append(path)
                    if len(G.edges)<300:  # 300 for weibo, 200 for news can reproduce
                        pa = [p for p in nx.all_simple_paths(G, start_node, target)]
                    else:
                        pa = [p for p in nx.all_shortest_paths(G, start_node, target)]
                    if len(pa)>1:
                        for p in pa:
                            if p != path:
                                # add long path number
                                all_edge.extend(p)
                                paths.append(p)
            for target, path in shortest_paths.items():
                if len(path) == 2:
                    if path[1] not in all_edge:
                        paths.append(path)
        else:
            for target, path in shortest_paths.items():
                if len(path) >=2:
                    paths.append(path)          
        return paths
    except nx.NetworkXNoPath:
        None
        
        



def convert_name_to_useid(profile):
    convert_id = {}
    for user_id, attributes in profile.items():
        # Create the new field "useid"
        if "# name" in attributes.keys():
            name = attributes["# name"]
            convert_id[name] = user_id  
    return convert_id


def split_path(cascade_path, max_length=5):
    chunks = []
    for i in range(0, len(cascade_path), max_length - 1):
        # Create a chunk of maximum length, ensuring overlap
        chunk = cascade_path[i:i + max_length]
        if len(chunk)>1:
            chunks.append(chunk)
    return chunks

def replace_username_with_id(text, user_id_dict):
    # Extract the username between @ and :
    match = re.search(r'@(/w+):', text)
    if match:
        username = match.group(1)
        # Look up the username in the dictionary
        user_id = user_id_dict.get(username)
        if user_id:
            # Replace the username with the user ID
            text = text.replace(f"@{username}:", f"支持'{user_id}'的言论")
        else:
            text = re.sub(r'@/w+:', '', text)
    return text

def textrank(text):
    # tr4w.analyze(text=text, lower=True, window=100)
    tr4s = TextRank4Sentence()
    tr4s.analyze(text=text, lower=True, source = 'all_filters')

    for sentence in tr4s.get_key_sentences(num=1):
        return sentence.sentence

def extract_keysentence(input_string,name_id_dict):
    input_string = input_string.replace("转发微博", "支持")

    first_slash_index = input_string.find("//")

    if first_slash_index == -1:
        text = textrank(input_string)
        if text:
            text = replace_username_with_id(text, name_id_dict)
            return text
        else:
            input_string = replace_username_with_id(input_string, name_id_dict)
            return input_string

    first_part = input_string[:first_slash_index]

    if first_part:
        text = textrank(first_part)
        if text:
            text = replace_username_with_id(text, name_id_dict)
            return text
        else:
            first_part = replace_username_with_id(first_part, name_id_dict)
            return first_part
    else:
        remaining_string = input_string[first_slash_index+2:]
        second_slash_index = remaining_string.find("//")
        if second_slash_index == -1:
            text=textrank(remaining_string)
            if text:
                text = replace_username_with_id(text, name_id_dict)
                return text
            else:
                remaining_string = replace_username_with_id(remaining_string, name_id_dict)
                return remaining_string
        
        second_part = remaining_string[:second_slash_index]
        text = textrank(second_part)
        if text:
            text = replace_username_with_id(text, name_id_dict)
            return text
        else:
            second_part = replace_username_with_id(second_part, name_id_dict)
            return second_part
    
def cascade_content(data):
    users = []
    time = []
    user=data["original user"]
    users.append(int(user))
    time.append(data["post time"])

    user_content_dic={}
    user_content_dic[user]=data.get("content")
    flag = 0
    for cascade in data.get("cascade", []):
        flag+=1
        user = cascade["user"]
        users.append(int(user))
        time.append(cascade["time"])

        content = cascade.get("content")
        user_content_dic[user]=content
        if flag >= 200:
            break

    return users, time, user_content_dic

def cascade_path(DAG, users, data):
    temp=[]
    for user in users:
        user=str(user)
        temp.append(user)

    t_G=DAG.subgraph(temp)
    paths=bfs_single_source_paths(t_G,data.get("original user"))
    return temp, paths

def construct_prompt(users,name_id_dict, user_content_dic, paths, profile):
    dic_list=[]

    for path in paths:
        order = [str(item) for item in users if str(item) in path]
        input='由用户id组成的回复时间顺序:'+str(order)+'。'
        input+='潜在影响路径:'+str(path)+'。'
        comments="每个用户发表内容:"
        for node in path: 
            input = input + f'{node}:影响力{profile[node]["# influence ability"]},活跃度{profile[node]["# active level"]}。'
            
            content = extract_keysentence(user_content_dic[node],name_id_dict)
            input = input + f'{node}说{content}。'

        dic={}
        dic['input']=input
        dic_list.append(dic)
    return dic_list


def construct_prompt_dataset(DAG, data, profile):
    output=[]
    name_id_dict = convert_name_to_useid(profile)
    for i, da in enumerate(data):
        dic={}
        users, time, user_content_dic = cascade_content(da)
        temp_user, paths = cascade_path(DAG, users, da)
        if len(paths)==0:
            if len(temp_user)>200:
                paths=split_path(temp_user[:200])
            else:
                paths=split_path(temp_user)
        dic_list = construct_prompt(users,name_id_dict, user_content_dic, paths, profile)
        dic["cascade"]=users
        dic["timestamp"]=time
        dic["prompt"]=dic_list
        if len(dic_list)==0:
            print(users) 
        output.append(dic)
        print(f'{i} cascade')
    return output

def data_to_json(out_data, file_path):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(out_data, file, ensure_ascii=False, indent=4)





def main():
    """Main function to construct prompts for the dataset."""
    # Load the graph
    graph_file='dataset/Weibo/graph.txt'  # or "data/news_final/graph.txt"

    cooccurance_edges_file='dataset/Weibo/cooccurance_edges.txt'  # or "data/news_final/cooccurance_edges.txt"
    DAG = create_DAG(graph_file,cooccurance_edges_file)

    print("the graph has already been constructed...")
    nodes = list(DAG.nodes)
    print(len(nodes))
    if len(nodes) < 2:
        raise ValueError("The graph must contain at least two nodes.")

    # Construct prompts
    file_path = 'dataset/Weibo/filtered_tweets.json'  # or "data/news_final/filtered_tweets.json"

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)


    profile_file='dataset/Weibo/augmented_user_profile.json'  # or "news_final/augmented_user_profile.json"

    with open(profile_file, 'r', encoding='utf-8') as file:
        profile = json.load(file)

    out_data = construct_prompt_dataset(DAG, data, profile)

    out_json_file = 'dataset/Weibo/prompt/our_path_w_all.json'  # or "news_final/prompt/our_path_w_all.json"
    data_to_json(out_data, out_json_file)


if __name__ == "__main__":
    main()



