import functools
import traceback
import os
from aoss_client.client import Client
from tqdm import tqdm
import zipfile
import shutil

def load_AOSS_data(wsi_path, cache_dir = '/home/mnt/cache'):
    if '<AOSS>' in wsi_path:
        wsi_path = wsi_path.replace('<AOSS>', 's3://aoss-pathtest2')

    if 's3://aoss-pathtest2' in wsi_path:
        local_wsi_path = get_aoss_data(wsi_path, cache_dir)
        if '.mrxs' in wsi_path:
            wsi_dir_path = wsi_path.replace('.mrxs', '/')
            local_wsi_dir_path = get_aoss_dir_data(wsi_dir_path, cache_dir)
        if '.zip' in wsi_path:
            local_wsi_path = extract_and_remove_zip(local_wsi_path)
        return local_wsi_path

    else:
        return wsi_path

class DownloadProgress:
    def __init__(self, filename):
        self._filename = filename
        self._size = 0  # 假设获取了文件的总大小
        self._seen_so_far = 0
        self._tqdm = tqdm(total=self._size, unit="B", unit_scale=True, desc=filename)

    def __call__(self, bytes_amount):
        self._seen_so_far += bytes_amount
        self._tqdm.update(bytes_amount)

    def close(self):
        self._tqdm.close()

def get_aoss_data(url, cache_dir = '/home/mnt/cache'):
    client = Client()  # 初始化一个 Client 实例
    # https://aoss-pathtest2.aoss.cn-sh-01.sensecoreapi-oss.cn/ABP-Pathology/TCT/reports/ABP_POC_gold_standard.xlsx?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=570A8A2D81A24C0191A6D17CE108045F%2F20241129%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20241129T065015Z&X-Amz-Expires=32400&X-Amz-SignedHeaders=host&response-content-type=application%2Foctet-stream&X-Amz-Signature=e65fc7c2ff4c4aa424d3a62ed11527741de2b76a40cb029a05eb6043b99e37ca
    # url = "s3://aoss-pathtest2/lustre/share_data/DATAMIA2/CZSY-Pathology/unknown/2024-09-02"
    # url = "s3://aoss-pathtest2/lustre/share_data/DATAMIA2/CZSY-Pathology/unknown"
    exists = client.contains(url)
    # True or False

    # files = client.get_file_iterator(url)
    # for p, k in files:
    #     # 读取指定前缀的数据列表信息
    #     print(f"p: {p}, k: {k}")

    # exit()
    # contents = client.list(url)
    # for content in contents:
    #     if content.endswith('/'):
    #         print('directory:', content)
    #     else:
    #         print('object:', content)
    #         pass
    #     cache_dir = '/home/mnt/cache'
    #     dl_url = os.path.join(url, content)
    #     filename = os.path.join(cache_dir, content)

    #     progress = DownloadProgress(content)
    #     progress._size = client.size(dl_url)  # 设置总大小

    #     # 大文件分片下载
    #     client.download_file(dl_url, filename, progress)

    if exists:
        dl_url = url
        content = url.split('/')[-1]
        filename = os.path.join(cache_dir, content)

        progress = DownloadProgress(content)
        progress._size = client.size(dl_url)  # 设置总大小

        # 大文件分片下载
        client.download_file(dl_url, filename, progress)
    else:
        print("ERROR: Not Found")
    print(f'Save to: {filename}')
    return filename


def get_aoss_dir_data(url, cache_dir = '/home/mnt/cache'):
    client = Client()  # 初始化一个 Client 实例
    exists = client.isdir(url)
    if url[-1] == '/':
        idx = -2
    else:
        idx= -1
    cur_cache_dir = os.path.join(cache_dir, url.split('/')[idx])
    os.makedirs(cur_cache_dir, exist_ok=True)
    if exists:
        contents_list = []

        files = client.get_file_iterator(url)
        print(url)
        for p, k in files:
            # 读取指定前缀的数据列表信息
            print(f"p: {p}")

            contents_list.append(p)
        for content in contents_list:
            dl_url_root = url.split('s3://')[-1]
            dl_url = os.path.join('s3://', content)
            content_name = content.split(dl_url_root)[-1]
            filename = cur_cache_dir +'/' + content_name

            progress = DownloadProgress(content)
            progress._size = client.size(dl_url)  # 设置总大小
            # 大文件分片下载
            local_file_dir = '/'.join(filename.split('/')[:-1])
            if not os.path.isdir(local_file_dir):
                os.makedirs(local_file_dir, exist_ok=True)
            else:
                client.download_file(dl_url, filename, progress)

    else:
        print("ERROR: Not Found - ", url)

    print(f'\nSave to: {cur_cache_dir}')
    return cur_cache_dir



def get_aoss_data_list(url, save_path = './list.txt'):
    client = Client()  # 初始化一个 Client 实例
    exists = client.isdir(url)
    file_list = []
    # True or False
    if exists:
        contents = client.list(url)
        for content in contents:
            if content.endswith('/'):
                # print('directory:', content)
                pass
            # elif content.contains('.zip'):
            #     pass
            # elif '/20241128/' in content or '/20241210/' in content:
            #     pass
            else:
                # print('object:', content)
                file_list.append(os.path.join(url, content))

    print(f"#Files: {len(file_list)}")

    with open(save_path, 'w') as f:
        f.write('\n'.join(file_list))

    return file_list


def get_aoss_all_data_list(url, save_path = './list.txt'):
    client = Client()  # 初始化一个 Client 实例
    exists = client.isdir(url)
    file_list = []
    # True or False
    if exists:
        contents_list = []

        files = client.get_file_iterator(url)
        print(url)
        for p, k in files:
            # # 读取指定前缀的数据列表信息
            # print(f"p: {p}")

            contents_list.append(p)
    for content in contents_list:
        if content.endswith('/'):
            # print('directory:', content)
            pass
        # elif content.contains('.zip'):
        #     pass
        # elif '/20241128/' in content or '/20241210/' in content:
        #     pass
        # elif '_gas_' in content:
        #     pass
        elif '/20241128/' not in content:
            pass
        else:
            # print('object:', content)
            file_list.append(os.path.join(url, content))

    print(f"#Files: {len(file_list)}")

    with open(save_path, 'w') as f:
        f.write('\n'.join(file_list))

    return file_list



def extract_and_remove_zip(zip_path):
    """
    解压 ZIP 文件到以压缩包名命名的新建文件夹中，找到其中的 .mrxs 文件，
    将该文件及其同名文件夹移动到上级目录，并清理原始文件夹和 ZIP 文件。

    :param zip_path: str, ZIP 文件路径
    :return: str, 移动后的 .mrxs 文件路径，如果未找到则返回 None
    """
    try:
        # 获取 ZIP 文件的目录和文件名（不含扩展名）
        zip_dir = os.path.dirname(zip_path)
        zip_name = os.path.splitext(os.path.basename(zip_path))[0]
        
        # 解压到以压缩包名命名的新建文件夹中
        extract_folder = os.path.join(zip_dir, zip_name)
        os.makedirs(extract_folder, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_folder)
        
        # 在新建文件夹中查找 .mrxs 文件
        mrxs_file = None
        for root, _, files in os.walk(extract_folder):
            for file in files:
                if file.endswith(".mrxs"):
                    mrxs_file = os.path.join(root, file)
                    break
            if mrxs_file:
                break
        
        if not mrxs_file:
            print(f"No .mrxs file found in {extract_folder}")
            shutil.rmtree(extract_folder)  # 删除新建文件夹
            os.remove(zip_path)           # 删除 ZIP 文件
            return None
        
        # 移动 .mrxs 文件和同名文件夹到上级目录
        mrxs_base_name = os.path.splitext(os.path.basename(mrxs_file))[0]
        mrxs_folder = os.path.join(os.path.dirname(mrxs_file), mrxs_base_name)
        new_mrxs_path = os.path.join(zip_dir, os.path.basename(mrxs_file))
        
        shutil.move(mrxs_file, new_mrxs_path)  # 移动 .mrxs 文件
        if os.path.exists(mrxs_folder):       # 如果同名文件夹存在
            new_folder_path = os.path.join(zip_dir, os.path.basename(mrxs_folder))
            shutil.move(mrxs_folder, new_folder_path)
        
        # 清理新建文件夹和 ZIP 文件
        shutil.rmtree(extract_folder)
        os.remove(zip_path)
        
        return new_mrxs_path

    except Exception as e:
        print(f"Error processing zip file: {zip_path}, error: {e}")
        return None




if __name__ == '__main__':
    # url = "s3://aoss-pathtest2/lustre/share_data/DATAMIA2/CZSY-Pathology/unknown/2024-09-02/202410157005.ibl"
    # print('remote_url', url)
    # local_url = get_aoss_data(url)
    # print('local_url', local_url)

    dir_url = 's3://aoss-pathtest2/RJ-Pathology/GI'
    file_list = get_aoss_all_data_list(dir_url,save_path='/home/mnt_shared/luyang/workspace/dev/UNI/idx/RJ_20241128_neg_int.txt')
    # dir_url = 's3://aoss-pathtest2/luyang/test_dir'
    # dir_url = 's3://aoss-pathtest2/luyang/dataset/dataset_GI/20240422/imgs/neg_int/16989/'
    # get_aoss_dir_data(dir_url)
    