import os

def process_file(input_path, output_path):
    with open(input_path, 'r', encoding='utf-8') as f_in:
        content = f_in.read()
    
    # 在每次出现 ">" 符号后添加换行符
    modified = content.replace('>', '>\n')
    
    with open(output_path, 'w', encoding='utf-8') as f_out:
        f_out.write(modified)

if __name__ == "__main__":
    for i in range(6):
        input_file = os.path.join("kitchen", "kitchen_"+str(i)+".urdf")
        output_file = os.path.join("kitchen", "new_kitchen_"+str(i)+".urdf")
        
        process_file(input_file, output_file)