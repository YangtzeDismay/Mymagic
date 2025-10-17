import argparse
import json
import os

import xxhash
import tqdm
import logging
import networkx as nx
from tqdm import tqdm
import time
import datetime


# 有效的节点类型列表 - 论文第6.1节提到的CamFlow系统调用类型
valid_node_type = ['file', 'process_memory', 'task', 'mmaped_file', 'path', 'socket', 'address', 'link']
CONSOLE_ARGUMENTS = None


def hashgen(l):
    """
    从字符串列表生成单个哈希值
    论文依据：第6.1节Datasets - 使用哈希函数将节点/边的属性转换为数值特征
    @l: 字符串值列表，可以是节点/边的属性
    返回: 单个哈希整数值
    """
    hasher = xxhash.xxh64()  # 使用xxHash64算法
    for e in l:  # 遍历列表中的每个字符串
        hasher.update(e)  # 更新哈希值
    return hasher.intdigest()  # 返回哈希整数


def parse_nodes(json_string, node_map):
    """
    解析可能包含节点（"activity"或"entity"）的CamFlow JSON字符串
    论文依据：第6.1节Datasets - CamFlow格式的系统调用日志解析
    解析的节点填充@node_map，这是一个字典，将CamFlow分配的唯一标识符UID映射到表示节点类型的哈希值
    """
    json_object = None
    try:
        # 如果@json_string中存在不可解码的内容，使用"ignore"
        json_object = json.loads(json_string)  # 解析JSON字符串
    except Exception as e:
        print("Exception ({}) occurred when parsing a node in JSON:".format(e))
        print(json_string)
        exit(1)  # 解析失败时退出程序
    
    if "activity" in json_object:  # 如果包含活动节点
        activity = json_object["activity"]
        for uid in activity:  # 遍历所有活动节点
            if not uid in node_map:  # 只解析未见过的节点
                if "prov:type" not in activity[uid]:  # 节点必须有类型
                    # 记录这个问题（如果启用了日志记录）
                    if CONSOLE_ARGUMENTS.verbose:
                        logging.debug("skipping a problematic activity node with no 'prov:type': {}".format(uid))
                else:
                    node_map[uid] = activity[uid]["prov:type"]  # 保存节点类型

    if "entity" in json_object:  # 如果包含实体节点
        entity = json_object["entity"]
        for uid in entity:  # 遍历所有实体节点
            if not uid in node_map:  # 只解析未见过的节点
                if "prov:type" not in entity[uid]:  # 节点必须有类型
                    if CONSOLE_ARGUMENTS.verbose:
                        logging.debug("skipping a problematic entity node with no 'prov:type': {}".format(uid))
                else:
                    node_map[uid] = entity[uid]["prov:type"]  # 保存节点类型


def parse_all_nodes(filename, node_map):
    """
    解析CamFlow数据中的所有节点
    论文依据：第6.1节Datasets - 提取所有系统实体的类型信息
    @filename: 要解析的CamFlow数据文件路径
    @node_map: 包含所有CamFlow节点到其哈希属性映射的字典
    """
    description = '\x1b[6;30;42m[STATUS]\x1b[0m Parsing nodes in CamFlow data from {}'.format(filename)
    pb = tqdm(desc=description, mininterval=1.0, unit=" recs")  # 创建进度条
    with open(filename, 'r') as f:  # 打开文件
        # CamFlow数据中的每一行可能包含多个溯源节点，我们调用@parse_nodes例程
        for line in f:  # 逐行读取
            pb.update()  # 更新进度条
            parse_nodes(line, node_map)  # 解析节点
    f.close()  # 关闭文件
    pb.close()  # 关闭进度条


def parse_all_edges(inputfile, outputfile, node_map, noencode):
    """
    从CamFlow数据文件@inputfile解析所有边（包括时间戳）到@outputfile
    论文依据：第6.1节Datasets - 提取系统调用事件和实体间关系
    在调用此函数之前，应该调用parse_all_nodes来填充@node_map
    如果设置了@noencode，我们不会将CamFlow生成的原始UUID哈希为整数
    返回从CamFlow数据集解析的有效边总数

    输出边列表的格式（如果未设置-s）：
        <source_node_id> \t <destination_node_id> \t <hashed_source_type>:<hashed_destination_type>:<hashed_edge_type>:<edge_logical_timestamp>
    如果设置了-s，每行格式为：
        <source_node_id> \t <destination_node_id> \t <hashed_source_type>:<hashed_destination_type>:<hashed_edge_type>:<edge_logical_timestamp>:<timestamp_stats>
    """
    total_edges = 0  # 总边数计数器
    smallest_timestamp = None  # 最小时间戳
    
    # 扫描整个文件以找到所有边中的最小时间戳
    # 仅当需要添加一些统计信息时才需要此步骤
    if CONSOLE_ARGUMENTS.stats:  # 如果需要统计信息
        description = '\x1b[6;30;42m[STATUS]\x1b[0m Scanning edges in CamFlow data from {}'.format(inputfile)
        pb = tqdm(desc=description, mininterval=1.0, unit=" recs")  # 创建进度条
        with open(inputfile, 'r') as f:  # 打开输入文件
            for line in f:  # 逐行读取
                pb.update()  # 更新进度条
                json_object = json.loads(line)  # 解析JSON

                if "used" in json_object:  # 处理"used"关系（实体被活动使用）
                    used = json_object["used"]
                    for uid in used:  # 遍历所有used关系
                        if "prov:type" not in used[uid]:  # 边必须有类型
                            continue
                        if "cf:date" not in used[uid]:  # 边必须有时间戳
                            continue
                        if "prov:entity" not in used[uid]:  # 必须有源实体
                            continue
                        if "prov:activity" not in used[uid]:  # 必须有目标活动
                            continue
                        srcUUID = used[uid]["prov:entity"]  # 源实体UUID
                        dstUUID = used[uid]["prov:activity"]  # 目标活动UUID
                        if srcUUID not in node_map:  # 源节点必须存在
                            continue
                        if dstUUID not in node_map:  # 目标节点必须存在
                            continue
                        timestamp_str = used[uid]["cf:date"]  # 获取时间戳字符串
                        ts = time.mktime(datetime.datetime.strptime(timestamp_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                        if smallest_timestamp == None or ts < smallest_timestamp:  # 更新最小时间戳
                            smallest_timestamp = ts

                if "wasGeneratedBy" in json_object:  # 处理"wasGeneratedBy"关系（实体被活动生成）
                    wasGeneratedBy = json_object["wasGeneratedBy"]
                    for uid in wasGeneratedBy:  # 遍历所有wasGeneratedBy关系
                        if "prov:type" not in wasGeneratedBy[uid]:  # 边必须有类型
                            continue
                        if "cf:date" not in wasGeneratedBy[uid]:  # 边必须有时间戳
                            continue
                        if "prov:entity" not in wasGeneratedBy[uid]:  # 必须有目标实体
                            continue
                        if "prov:activity" not in wasGeneratedBy[uid]:  # 必须有源活动
                            continue
                        srcUUID = wasGeneratedBy[uid]["prov:activity"]  # 源活动UUID
                        dstUUID = wasGeneratedBy[uid]["prov:entity"]  # 目标实体UUID
                        if srcUUID not in node_map:  # 源节点必须存在
                            continue
                        if dstUUID not in node_map:  # 目标节点必须存在
                            continue
                        timestamp_str = wasGeneratedBy[uid]["cf:date"]  # 获取时间戳字符串
                        ts = time.mktime(datetime.datetime.strptime(timestamp_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                        if smallest_timestamp == None or ts < smallest_timestamp:  # 更新最小时间戳
                            smallest_timestamp = ts

                if "wasInformedBy" in json_object:  # 处理"wasInformedBy"关系（活动间信息传递）
                    wasInformedBy = json_object["wasInformedBy"]
                    for uid in wasInformedBy:  # 遍历所有wasInformedBy关系
                        if "prov:type" not in wasInformedBy[uid]:  # 边必须有类型
                            continue
                        if "cf:date" not in wasInformedBy[uid]:  # 边必须有时间戳
                            continue
                        if "prov:informant" not in wasInformedBy[uid]:  # 必须有源活动
                            continue
                        if "prov:informed" not in wasInformedBy[uid]:  # 必须有目标活动
                            continue
                        srcUUID = wasInformedBy[uid]["prov:informant"]  # 源活动UUID
                        dstUUID = wasInformedBy[uid]["prov:informed"]  # 目标活动UUID
                        if srcUUID not in node_map:  # 源节点必须存在
                            continue
                        if dstUUID not in node_map:  # 目标节点必须存在
                            continue
                        timestamp_str = wasInformedBy[uid]["cf:date"]  # 获取时间戳字符串
                        ts = time.mktime(datetime.datetime.strptime(timestamp_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                        if smallest_timestamp == None or ts < smallest_timestamp:  # 更新最小时间戳
                            smallest_timestamp = ts

                if "wasDerivedFrom" in json_object:  # 处理"wasDerivedFrom"关系（实体间派生关系）
                    wasDerivedFrom = json_object["wasDerivedFrom"]
                    for uid in wasDerivedFrom:  # 遍历所有wasDerivedFrom关系
                        if "prov:type" not in wasDerivedFrom[uid]:  # 边必须有类型
                            continue
                        if "cf:date" not in wasDerivedFrom[uid]:  # 边必须有时间戳
                            continue
                        if "prov:usedEntity" not in wasDerivedFrom[uid]:  # 必须有源实体
                            continue
                        if "prov:generatedEntity" not in wasDerivedFrom[uid]:  # 必须有目标实体
                            continue
                        srcUUID = wasDerivedFrom[uid]["prov:usedEntity"]  # 源实体UUID
                        dstUUID = wasDerivedFrom[uid]["prov:generatedEntity"]  # 目标实体UUID
                        if srcUUID not in node_map:  # 源节点必须存在
                            continue
                        if dstUUID not in node_map:  # 目标节点必须存在
                            continue
                        timestamp_str = wasDerivedFrom[uid]["cf:date"]  # 获取时间戳字符串
                        ts = time.mktime(datetime.datetime.strptime(timestamp_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                        if smallest_timestamp == None or ts < smallest_timestamp:  # 更新最小时间戳
                            smallest_timestamp = ts

                if "wasAssociatedWith" in json_object:  # 处理"wasAssociatedWith"关系（代理与活动关联）
                    wasAssociatedWith = json_object["wasAssociatedWith"]
                    for uid in wasAssociatedWith:  # 遍历所有wasAssociatedWith关系
                        if "prov:type" not in wasAssociatedWith[uid]:  # 边必须有类型
                            continue
                        if "cf:date" not in wasAssociatedWith[uid]:  # 边必须有时间戳
                            continue
                        if "prov:agent" not in wasAssociatedWith[uid]:  # 必须有代理
                            continue
                        if "prov:activity" not in wasAssociatedWith[uid]:  # 必须有活动
                            continue
                        srcUUID = wasAssociatedWith[uid]["prov:agent"]  # 代理UUID
                        dstUUID = wasAssociatedWith[uid]["prov:activity"]  # 活动UUID
                        if srcUUID not in node_map:  # 源节点必须存在
                            continue
                        if dstUUID not in node_map:  # 目标节点必须存在
                            continue
                        timestamp_str = wasAssociatedWith[uid]["cf:date"]  # 获取时间戳字符串
                        ts = time.mktime(datetime.datetime.strptime(timestamp_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                        if smallest_timestamp == None or ts < smallest_timestamp:  # 更新最小时间戳
                            smallest_timestamp = ts
        f.close()  # 关闭文件
        pb.close()  # 关闭进度条

    # 我们将再次遍历CamFlow数据并将边列表输出到文件
    output = open(outputfile, "w+")  # 打开输出文件
    description = '\x1b[6;30;42m[STATUS]\x1b[0m Parsing edges in CamFlow data from {}'.format(inputfile)
    pb = tqdm(desc=description, mininterval=1.0, unit=" recs")  # 创建进度条
    with open(inputfile, 'r') as f:  # 打开输入文件
        for line in f:  # 逐行读取
            pb.update()  # 更新进度条
            json_object = json.loads(line)  # 解析JSON

            if "used" in json_object:  # 处理"used"关系
                used = json_object["used"]
                for uid in used:  # 遍历所有used关系
                    if "prov:type" not in used[uid]:  # 边必须有类型
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (used) record without type: {}".format(uid))
                        continue
                    else:
                        edgetype = "used"  # 设置边类型
                    # cf:id用作逻辑时间戳来排序边
                    if "cf:id" not in used[uid]:  # 边必须有逻辑时间戳
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (used) record without logical timestamp: {}".format(uid))
                        continue
                    else:
                        timestamp = used[uid]["cf:id"]  # 获取逻辑时间戳
                    if "prov:entity" not in used[uid]:  # 边的源节点必须存在
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug(
                                "edge (used/{}) record without source UUID: {}".format(used[uid]["prov:type"], uid))
                        continue
                    if "prov:activity" not in used[uid]:  # 边的目标节点必须存在
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug(
                                "edge (used/{}) record without destination UUID: {}".format(used[uid]["prov:type"],
                                                                                            uid))
                        continue
                    srcUUID = used[uid]["prov:entity"]  # 源实体UUID
                    dstUUID = used[uid]["prov:activity"]  # 目标活动UUID
                    # 源节点和目标节点都必须存在于@node_map中
                    if srcUUID not in node_map:  # 源节点不存在
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug(
                                "edge (used/{}) record with an unseen srcUUID: {}".format(used[uid]["prov:type"], uid))
                        continue
                    else:
                        srcVal = node_map[srcUUID]  # 获取源节点类型
                    if dstUUID not in node_map:  # 目标节点不存在
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug(
                                "edge (used/{}) record with an unseen dstUUID: {}".format(used[uid]["prov:type"], uid))
                        continue
                    else:
                        dstVal = node_map[dstUUID]  # 获取目标节点类型
                    if "cf:date" not in used[uid]:  # 边必须有时间戳
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (used) record without timestamp: {}".format(uid))
                        continue
                    else:
                        # 仅当需要记录CamFlow数据集的统计信息时才记录@adjusted_ts
                        if CONSOLE_ARGUMENTS.stats:
                            ts_str = used[uid]["cf:date"]  # 获取时间戳字符串
                            ts = time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())  # 转换为时间戳
                            adjusted_ts = ts - smallest_timestamp  # 计算调整后的时间戳
                    if "cf:jiffies" not in used[uid]:  # 边必须有jiffies时间戳
                        # 如果启用了详细模式，记录这个问题
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (used) record without jiffies: {}".format(uid))
                        continue
                    else:
                        # 仅当设置了该选项时才记录@jiffies
                        if CONSOLE_ARGUMENTS.jiffies:
                            jiffies = used[uid]["cf:jiffies"]  # 获取jiffies值
                    total_edges += 1  # 增加边计数器
                    
                    # 根据编码选项输出边
                    if noencode:  # 不编码模式
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp, adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp))
                    else:  # 编码模式
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal, edgetype, timestamp))

            if "wasGeneratedBy" in json_object:
                wasGeneratedBy = json_object["wasGeneratedBy"]
                for uid in wasGeneratedBy:
                    if "prov:type" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy) record without type: {}".format(uid))
                        continue
                    else:
                        edgetype = "wasGeneratedBy"
                    if "cf:id" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy) record without logical timestamp: {}".format(uid))
                        continue
                    else:
                        timestamp = wasGeneratedBy[uid]["cf:id"]
                    if "prov:entity" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy/{}) record without source UUID: {}".format(
                                wasGeneratedBy[uid]["prov:type"], uid))
                        continue
                    if "prov:activity" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy/{}) record without destination UUID: {}".format(
                                wasGeneratedBy[uid]["prov:type"], uid))
                        continue
                    srcUUID = wasGeneratedBy[uid]["prov:activity"]
                    dstUUID = wasGeneratedBy[uid]["prov:entity"]
                    if srcUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy/{}) record with an unseen srcUUID: {}".format(
                                wasGeneratedBy[uid]["prov:type"], uid))
                        continue
                    else:
                        srcVal = node_map[srcUUID]
                    if dstUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy/{}) record with an unsen dstUUID: {}".format(
                                wasGeneratedBy[uid]["prov:type"], uid))
                        continue
                    else:
                        dstVal = node_map[dstUUID]
                    if "cf:date" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy) record without timestamp: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            ts_str = wasGeneratedBy[uid]["cf:date"]
                            ts = time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())
                            adjusted_ts = ts - smallest_timestamp
                    if "cf:jiffies" not in wasGeneratedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasGeneratedBy) record without jiffies: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.jiffies:
                            jiffies = wasGeneratedBy[uid]["cf:jiffies"]
                    total_edges += 1
                    if noencode:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp))
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal,
                                                               edgetype, timestamp))

            if "wasInformedBy" in json_object:
                wasInformedBy = json_object["wasInformedBy"]
                for uid in wasInformedBy:
                    if "prov:type" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy) record without type: {}".format(uid))
                        continue
                    else:
                        edgetype = "wasInformedBy"
                    if "cf:id" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy) record without logical timestamp: {}".format(uid))
                        continue
                    else:
                        timestamp = wasInformedBy[uid]["cf:id"]
                    if "prov:informant" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy/{}) record without source UUID: {}".format(
                                wasInformedBy[uid]["prov:type"], uid))
                        continue
                    if "prov:informed" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy/{}) record without destination UUID: {}".format(
                                wasInformedBy[uid]["prov:type"], uid))
                        continue
                    srcUUID = wasInformedBy[uid]["prov:informant"]
                    dstUUID = wasInformedBy[uid]["prov:informed"]
                    if srcUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy/{}) record with an unseen srcUUID: {}".format(
                                wasInformedBy[uid]["prov:type"], uid))
                        continue
                    else:
                        srcVal = node_map[srcUUID]
                    if dstUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy/{}) record with an unseen dstUUID: {}".format(
                                wasInformedBy[uid]["prov:type"], uid))
                        continue
                    else:
                        dstVal = node_map[dstUUID]
                    if "cf:date" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy) record without timestamp: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            ts_str = wasInformedBy[uid]["cf:date"]
                            ts = time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())
                            adjusted_ts = ts - smallest_timestamp
                    if "cf:jiffies" not in wasInformedBy[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasInformedBy) record without jiffies: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.jiffies:
                            jiffies = wasInformedBy[uid]["cf:jiffies"]
                    total_edges += 1
                    if noencode:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp))
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal,
                                                               edgetype, timestamp))

            if "wasDerivedFrom" in json_object:
                wasDerivedFrom = json_object["wasDerivedFrom"]
                for uid in wasDerivedFrom:
                    if "prov:type" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom) record without type: {}".format(uid))
                        continue
                    else:
                        edgetype = "wasDerivedFrom"
                    if "cf:id" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom) record without logical timestamp: {}".format(uid))
                            continue
                    else:
                        timestamp = wasDerivedFrom[uid]["cf:id"]
                    if "prov:usedEntity" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom/{}) record without source UUID: {}".format(
                                wasDerivedFrom[uid]["prov:type"], uid))
                        continue
                    if "prov:generatedEntity" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom/{}) record without destination UUID: {}".format(
                                wasDerivedFrom[uid]["prov:type"], uid))
                        continue
                    srcUUID = wasDerivedFrom[uid]["prov:usedEntity"]
                    dstUUID = wasDerivedFrom[uid]["prov:generatedEntity"]
                    if srcUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom/{}) record with an unseen srcUUID: {}".format(
                                wasDerivedFrom[uid]["prov:type"], uid))
                        continue
                    else:
                        srcVal = node_map[srcUUID]
                    if dstUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom/{}) record with an unseen dstUUID: {}".format(
                                wasDerivedFrom[uid]["prov:type"], uid))
                        continue
                    else:
                        dstVal = node_map[dstUUID]
                    if "cf:date" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom) record without timestamp: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            ts_str = wasDerivedFrom[uid]["cf:date"]
                            ts = time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())
                            adjusted_ts = ts - smallest_timestamp
                    if "cf:jiffies" not in wasDerivedFrom[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasDerivedFrom) record without jiffies: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.jiffies:
                            jiffies = wasDerivedFrom[uid]["cf:jiffies"]
                    total_edges += 1
                    if noencode:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp))
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal,
                                                               edgetype, timestamp))

            if "wasAssociatedWith" in json_object:
                wasAssociatedWith = json_object["wasAssociatedWith"]
                for uid in wasAssociatedWith:
                    if "prov:type" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith) record without type: {}".format(uid))
                        continue
                    else:
                        edgetype = "wasAssociatedWith"
                    if "cf:id" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith) record without logical timestamp: {}".format(uid))
                        continue
                    else:
                        timestamp = wasAssociatedWith[uid]["cf:id"]
                    if "prov:agent" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith/{}) record without source UUID: {}".format(
                                wasAssociatedWith[uid]["prov:type"], uid))
                        continue
                    if "prov:activity" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith/{}) record without destination UUID: {}".format(
                                wasAssociatedWith[uid]["prov:type"], uid))
                        continue
                    srcUUID = wasAssociatedWith[uid]["prov:agent"]
                    dstUUID = wasAssociatedWith[uid]["prov:activity"]
                    if srcUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith/{}) record with an unseen srcUUID: {}".format(
                                wasAssociatedWith[uid]["prov:type"], uid))
                        continue
                    else:
                        srcVal = node_map[srcUUID]
                    if dstUUID not in node_map:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith/{}) record with an unseen dstUUID: {}".format(
                                wasAssociatedWith[uid]["prov:type"], uid))
                        continue
                    else:
                        dstVal = node_map[dstUUID]
                    if "cf:date" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith) record without timestamp: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            ts_str = wasAssociatedWith[uid]["cf:date"]
                            ts = time.mktime(datetime.datetime.strptime(ts_str, "%Y:%m:%dT%H:%M:%S").timetuple())
                            adjusted_ts = ts - smallest_timestamp
                    if "cf:jiffies" not in wasAssociatedWith[uid]:
                        if CONSOLE_ARGUMENTS.verbose:
                            logging.debug("edge (wasAssociatedWith) record without jiffies: {}".format(uid))
                        continue
                    else:
                        if CONSOLE_ARGUMENTS.jiffies:
                            jiffies = wasAssociatedWith[uid]["cf:jiffies"]
                    total_edges += 1
                    if noencode:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(srcUUID, dstUUID, srcVal, dstVal, edgetype, timestamp))
                    else:
                        if CONSOLE_ARGUMENTS.stats:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  adjusted_ts))
                        elif CONSOLE_ARGUMENTS.jiffies:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal,
                                                                  dstVal, edgetype, timestamp,
                                                                  jiffies))
                        else:
                            output.write(
                                "{}\t{}\t{}:{}:{}:{}\n".format(hashgen([srcUUID]), hashgen([dstUUID]), srcVal, dstVal,
                                                               edgetype, timestamp))
    f.close()  # 关闭输入文件
    output.close()  # 关闭输出文件
    pb.close()  # 关闭进度条
    return total_edges  # 返回总边数


def read_single_graph(file_name, threshold):
    """
    读取单个图文件并解析边信息
    论文依据：第6.1节Datasets - 将TSV格式的边列表转换为图结构
    """
    graph = []  # 存储图的边列表
    edge_cnt = 0  # 边计数器
    with open(file_name, 'r') as f:  # 打开文件
        for line in f:  # 逐行读取
            try:
                edge = line.strip().split("\t")  # 按制表符分割
                new_edge = [edge[0], edge[1]]  # 源节点和目标节点
                attributes = edge[2].strip().split(":")  # 解析属性
                source_node_type = attributes[0]  # 源节点类型
                destination_node_type = attributes[1]  # 目标节点类型
                edge_type = attributes[2]  # 边类型
                edge_order = attributes[3]  # 边顺序

                new_edge.append(source_node_type)  # 添加源节点类型
                new_edge.append(destination_node_type)  # 添加目标节点类型
                new_edge.append(edge_type)  # 添加边类型
                new_edge.append(edge_order)  # 添加边顺序
                graph.append(new_edge)  # 添加到图列表
                edge_cnt += 1  # 增加边计数器
            except:
                print("{}".format(line))  # 打印有问题的行
    f.close()  # 关闭文件
    graph.sort(key=lambda e: e[5])  # 按边顺序排序
    if len(graph) <= threshold:  # 如果图大小不超过阈值
        return graph  # 返回完整图
    else:
        return graph[:threshold]  # 返回截断的图


def process_graph(name, threshold):
    """
    处理图并构建NetworkX图对象
    论文依据：第6.1节Datasets - 构建用于图神经网络的图结构
    """
    graph = read_single_graph(name, threshold)  # 读取图文件
    result_graph = nx.DiGraph()  # 创建有向图
    cnt = 0  # 计数器
    for num, edge in enumerate(graph):  # 遍历所有边
        cnt += 1  # 增加计数器
        src, dst, src_type, dst_type, edge_type = edge[:5]  # 提取边信息
        if src_type in valid_node_type and dst_type in valid_node_type:  # 检查节点类型是否有效
            if not result_graph.has_node(src):  # 如果源节点不存在
                result_graph.add_node(src, type=src_type)  # 添加源节点
            if not result_graph.has_node(dst):  # 如果目标节点不存在
                result_graph.add_node(dst, type=dst_type)  # 添加目标节点
            if not result_graph.has_edge(src, dst):  # 如果边不存在
                result_graph.add_edge(src, dst, type=edge_type)  # 添加边
                if bidirection:  # 如果需要双向边
                    result_graph.add_edge(dst, src, type='reverse_{}'.format(edge_type))  # 添加反向边
    return cnt, result_graph  # 返回边数和图对象


# 全局变量用于存储节点和边的类型信息
node_type_list = []  # 节点类型列表
edge_type_list = []  # 边类型列表
node_type_dict = {}  # 节点类型字典
edge_type_dict = {}  # 边类型字典


def format_graph(g, name):
    """
    格式化图并保存为JSON格式
    论文依据：第6.1节Datasets - 将图转换为标准格式用于后续处理
    """
    new_g = nx.DiGraph()  # 创建新的有向图
    node_map = {}  # 节点映射字典
    node_cnt = 0  # 节点计数器
    for n in g.nodes:  # 遍历所有节点
        node_map[n] = node_cnt  # 创建节点映射
        new_g.add_node(node_cnt, type=g.nodes[n]['type'])  # 添加节点
        node_cnt += 1  # 增加节点计数器
    for e in g.edges:  # 遍历所有边
        new_g.add_edge(node_map[e[0]], node_map[e[1]], type=g.edges[e]['type'])  # 添加边
    
    # 统计节点类型
    for n in new_g.nodes:  # 遍历所有节点
        node_type = new_g.nodes[n]['type']  # 获取节点类型
        if not node_type in node_type_dict:  # 如果是新类型
            node_type_list.append(node_type)  # 添加到类型列表
            node_type_dict[node_type] = 1  # 初始化计数
        else:
            node_type_dict[node_type] += 1  # 增加计数
    
    # 统计边类型
    for e in new_g.edges:  # 遍历所有边
        edge_type = new_g.edges[e]['type']  # 获取边类型
        if not edge_type in edge_type_dict:  # 如果是新类型
            edge_type_list.append(edge_type)  # 添加到类型列表
            edge_type_dict[edge_type] = 1  # 初始化计数
        else:
            edge_type_dict[edge_type] += 1  # 增加计数
    
    # 将类型名称转换为索引
    for n in new_g.nodes:  # 遍历所有节点
        new_g.nodes[n]['type'] = node_type_list.index(new_g.nodes[n]['type'])  # 转换为索引
    for e in new_g.edges:  # 遍历所有边
        new_g.edges[e]['type'] = edge_type_list.index(new_g.edges[e]['type'])  # 转换为索引
    
    # 保存为JSON格式
    with open('{}.json'.format(name), 'w', encoding='utf-8') as f:  # 打开JSON文件
        json.dump(nx.node_link_data(new_g), f)  # 保存图数据


if __name__ == "__main__":
    """
    主函数：处理Wget数据集的CamFlow日志
    论文依据：第6.1节Datasets - Unicorn Wget数据集的预处理流程
    """
    parser = argparse.ArgumentParser(description='Convert CamFlow JSON to Unicorn edgelist')  # 创建参数解析器
    args = parser.parse_args()  # 解析命令行参数
    args.stats = False  # 不生成统计信息
    args.verbose = False  # 不启用详细模式
    args.jiffies = False  # 不包含jiffies信息
    args.input = '../data/wget/raw/'  # 输入目录
    args.output = '../data/wget/processed/'  # 输出目录
    args.final_output = '../data/wget/final/'  # 最终输出目录
    args.noencode = False  # 启用编码模式
    
    # 创建必要的目录
    if not os.path.exists(args.input):
        os.mkdir(args.input)  # 创建输入目录
    if not os.path.exists(args.output):
        os.mkdir(args.output)  # 创建输出目录
    if not os.path.exists(args.final_output):
        os.mkdir(args.final_output)  # 创建最终输出目录
    CONSOLE_ARGUMENTS = args  # 设置全局参数

    if args.verbose:  # 如果启用详细模式
        logging.basicConfig(filename=args.log, level=logging.DEBUG)  # 设置日志
    
    cnt = 0  # 文件计数器
    fname_list = []  # 文件名列表
    
    # 生成文件名列表（论文第6.1节提到的150个图）
    for i in range(150):  # 150个图
        if i < 25:  # 前25个是攻击图
            fname_list.append('wget-baseline-attack-' + str(i) + '.log')  # 攻击日志文件名
        else:  # 后125个是正常图
            fname_list.append('wget-normal-' + str(i - 25) + '.log')  # 正常日志文件名
    
    # 处理每个日志文件
    for fname in fname_list:  # 遍历所有文件名
        cnt += 1  # 增加文件计数器
        node_map = dict()  # 创建节点映射字典
        parse_all_nodes(args.input + '/{}'.format(fname), node_map)  # 解析所有节点
        total_edges = parse_all_edges(args.input + '/{}'.format(fname), args.output + '/{}.log'.format(cnt), node_map,
                                      args.noencode)  # 解析所有边
        if args.stats:  # 如果需要统计信息
            total_nodes = len(node_map)  # 计算总节点数
            stats = open(args.stats_file + '/{}.log'.format(cnt), "a+")  # 打开统计文件
            stats.write("{},{},{}\n".format(args.input + '/{}'.format(fname), total_nodes, total_edges))  # 写入统计信息

    bidirection = False  # 不添加双向边
    threshold = 10000000  # 阈值设为无穷大
    interaction_dict = []  # 交互字典
    graph_cnt = 0  # 图计数器
    result_graphs = []  # 结果图列表
    input = args.output  # 输入目录
    base = args.final_output  # 基础输出目录

    line_cnt = 0  # 行计数器
    
    # 处理每个图文件
    for i in tqdm(range(cnt)):  # 遍历所有图文件
        single_cnt, result_graph = process_graph('{}{}.log'.format(input, i + 1), threshold)  # 处理单个图
        format_graph(result_graph, '{}{}'.format(base, i))  # 格式化图
        line_cnt += single_cnt  # 增加行计数器

    # 输出统计信息
    print(line_cnt // 150)  # 平均每图的边数
    print(len(node_type_list))  # 节点类型数量
    print(node_type_dict)  # 节点类型统计
    print(len(edge_type_list))  # 边类型数量
    print(edge_type_dict)  # 边类型统计

