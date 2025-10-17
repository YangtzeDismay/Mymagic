import torch  # PyTorch深度学习框架
import torch.nn as nn  # PyTorch神经网络模块
from dgl.ops import edge_softmax  # DGL边softmax操作，用于注意力权重归一化
import dgl.function as fn  # DGL函数式消息传递接口
from dgl.utils import expand_as_pair  # DGL工具函数，处理异构图输入维度
from utils.utils import create_activation  # 导入激活函数创建工具


class GAT(nn.Module):  # 图注意力网络类 - 论文第4.2.2节核心模块
    """
    图注意力网络(Graph Attention Network) - 论文第4.2.2节Graph Encoder实现
    多层GAT用于学习节点的表示，通过注意力机制捕获图结构信息
    """
    def __init__(self,  # GAT初始化函数
                 n_dim,  # 节点特征维度
                 e_dim,  # 边特征维度
                 hidden_dim,  # 隐藏层维度
                 out_dim,  # 输出维度
                 n_layers,  # GAT层数 - 论文推荐2-4层
                 n_heads,  # 注意力头数 - 论文固定为4
                 n_heads_out,  # 输出层注意力头数
                 activation,  # 激活函数
                 feat_drop,  # 特征dropout率
                 attn_drop,  # 注意力dropout率
                 negative_slope,  # LeakyReLU负斜率
                 residual,  # 残差连接标志
                 norm,  # 归一化层
                 concat_out=False,  # 是否拼接多头输出
                 encoding=False  # 编码/解码模式标志
                 ):
        super(GAT, self).__init__()  # 调用父类初始化
        self.out_dim = out_dim  # 输出维度
        self.n_heads = n_heads  # 注意力头数
        self.n_layers = n_layers  # GAT层数
        self.gats = nn.ModuleList()  # GAT层列表
        self.concat_out = concat_out  # 多头输出拼接标志

        # 设置最后一层的配置 - 编码器和解码器有不同的输出设置
        last_activation = create_activation(activation) if encoding else None  # 编码器有激活，解码器无
        last_residual = (encoding and residual)  # 编码器使用残差连接
        last_norm = norm if encoding else None  # 编码器使用归一化

        if self.n_layers == 1:  # 单层GAT情况
            self.gats.append(GATConv(  # 添加单个GAT卷积层
                n_dim, e_dim, out_dim, n_heads_out, feat_drop, attn_drop, negative_slope,
                last_residual, norm=last_norm, concat_out=self.concat_out
            ))
        else:  # 多层GAT情况
            # 第一层：输入层 → 隐藏层
            self.gats.append(GATConv(  # 输入层GAT
                n_dim, e_dim, hidden_dim, n_heads, feat_drop, attn_drop, negative_slope,
                residual, create_activation(activation),  # 中间层使用激活函数
                norm=norm, concat_out=self.concat_out
            ))
            # 中间层：隐藏层 → 隐藏层
            for _ in range(1, self.n_layers - 1):  # 添加中间隐藏层
                self.gats.append(GATConv(
                    hidden_dim * self.n_heads, e_dim, hidden_dim, n_heads,  # 多头拼接后的维度
                    feat_drop, attn_drop, negative_slope,
                    residual, create_activation(activation),
                    norm=norm, concat_out=self.concat_out
                ))
            # 输出层：隐藏层 → 输出层
            self.gats.append(GATConv(  # 输出层GAT
                hidden_dim * self.n_heads, e_dim, out_dim, n_heads_out,
                feat_drop, attn_drop, negative_slope,
                last_residual, last_activation, norm=last_norm, concat_out=self.concat_out
            ))
        self.head = nn.Identity()  # 恒等映射头，用于下游任务

    def forward(self, g, input_feature, return_hidden=False):  # GAT前向传播
        """
        GAT前向传播 - 论文第4.2.2节Graph Encoder实现
        通过多层注意力机制学习节点表示
        """
        h = input_feature  # 初始节点特征
        hidden_list = []  # 存储每层隐藏状态
        for layer in range(self.n_layers):  # 逐层前向传播
            h = self.gats[layer](g, h)  # 通过GAT层处理
            hidden_list.append(h)  # 保存该层输出
        if return_hidden:  # 如果需要返回中间层状态
            return self.head(h), hidden_list  # 返回最终输出和所有中间状态
        else:
            return self.head(h)  # 只返回最终输出

    def reset_classifier(self, num_classes):  # 重置分类器头
        """重置分类器 - 用于下游分类任务  判断是否是恶意节点  or knn聚类"""
        self.head = nn.Linear(self.num_heads * self.out_dim, num_classes)


class GATConv(nn.Module):  # GAT卷积层 - 论文中的核心注意力机制
    """
    GAT卷积层 - 实现论文中的注意力机制
    包含节点特征、边特征和注意力权重的计算
    """
    def __init__(self,  # GAT卷积层初始化
                 in_dim,  # 输入特征维度
                 e_dim,  # 边特征维度
                 out_dim,  # 输出特征维度
                 n_heads,  # 注意力头数
                 feat_drop=0.0,  # 特征dropout率
                 attn_drop=0.0,  # 注意力dropout率
                 negative_slope=0.2,  # LeakyReLU负斜率
                 residual=False,  # 残差连接标志
                 activation=None,  # 激活函数
                 allow_zero_in_degree=False,  # 允许零入度节点
                 bias=True,  # 偏置项标志
                 norm=None,  # 归一化层
                 concat_out=True):  # 多头输出拼接标志
        super(GATConv, self).__init__()  # 调用父类初始化
        self.n_heads = n_heads  # 注意力头数
        self.src_feat, self.dst_feat = expand_as_pair(in_dim)  # 处理异构图的源/目标特征维度
        self.edge_feat = e_dim  # 边特征维度
        self.out_feat = out_dim  # 输出特征维度
        self.allow_zero_in_degree = allow_zero_in_degree  # 零入度节点处理
        self.concat_out = concat_out  # 多头输出拼接标志

        if isinstance(in_dim, tuple):  # 异构图情况：源节点和目标节点特征维度不同
            # 分别为源节点和目标节点创建线性变换
            self.fc_node_embedding = nn.Linear(  # 节点嵌入变换
                self.src_feat, self.out_feat * self.n_heads, bias=False)
            self.fc_src = nn.Linear(self.src_feat, self.out_feat * self.n_heads, bias=False)  # 源节点变换
            self.fc_dst = nn.Linear(self.dst_feat, self.out_feat * self.n_heads, bias=False)  # 目标节点变换
        else:  # 同构图情况：所有节点特征维度相同
            self.fc_node_embedding = nn.Linear(  # 节点嵌入变换
                self.src_feat, self.out_feat * self.n_heads, bias=False)
            self.fc = nn.Linear(self.src_feat, self.out_feat * self.n_heads, bias=False)  # 统一节点变换
        self.edge_fc = nn.Linear(self.edge_feat, self.out_feat * self.n_heads, bias=False)  # 边特征变换
        # 注意力权重参数 - 论文中的注意力机制核心
        self.attn_h = nn.Parameter(torch.FloatTensor(size=(1, self.n_heads, self.out_feat)))  # 节点注意力权重
        self.attn_e = nn.Parameter(torch.FloatTensor(size=(1, self.n_heads, self.out_feat)))  # 边注意力权重
        self.attn_t = nn.Parameter(torch.FloatTensor(size=(1, self.n_heads, self.out_feat)))  # 目标节点注意力权重
        self.feat_drop = nn.Dropout(feat_drop)  # 特征dropout层
        self.attn_drop = nn.Dropout(attn_drop)  # 注意力dropout层
        self.leaky_relu = nn.LeakyReLU(negative_slope)  # LeakyReLU激活函数
        if bias:  # 如果使用偏置
            self.bias = nn.Parameter(torch.FloatTensor(size=(1, self.n_heads, self.out_feat)))
        else:
            self.register_buffer('bias', None)  # 不使用偏置
        if residual:  # 如果使用残差连接
            if self.dst_feat != self.n_heads * self.out_feat:  # 维度不匹配时需要变换
                self.res_fc = nn.Linear(
                    self.dst_feat, self.n_heads * self.out_feat, bias=False)
            else:
                self.res_fc = nn.Identity()  # 维度匹配时使用恒等映射
        else:
            self.register_buffer('res_fc', None)  # 不使用残差连接
        self.reset_parameters()  # 重置参数
        self.activation = activation  # 激活函数
        self.norm = norm  # 归一化层
        if norm is not None:  # 如果使用归一化
            self.norm = norm(self.n_heads * self.out_feat)

    def reset_parameters(self):  # 参数初始化
        """参数初始化 - 使用Xavier初始化策略"""
        gain = nn.init.calculate_gain('relu')  # 计算ReLU的增益
        nn.init.xavier_normal_(self.edge_fc.weight, gain=gain)  # 边特征变换权重初始化
        if hasattr(self, 'fc'):  # 同构图的节点变换权重初始化
            nn.init.xavier_normal_(self.fc.weight, gain=gain)
        else:  # 异构图的源/目标节点变换权重初始化
            nn.init.xavier_normal_(self.fc_src.weight, gain=gain)
            nn.init.xavier_normal_(self.fc_dst.weight, gain=gain)
        # 注意力权重参数初始化
        nn.init.xavier_normal_(self.attn_h, gain=gain)
        nn.init.xavier_normal_(self.attn_e, gain=gain)
        nn.init.xavier_normal_(self.attn_t, gain=gain)
        if self.bias is not None:  # 偏置初始化
            nn.init.constant_(self.bias, 0)
        if isinstance(self.res_fc, nn.Linear):  # 残差连接权重初始化
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)

    def set_allow_zero_in_degree(self, set_value):  # 设置零入度节点处理
        """设置是否允许零入度节点"""
        self.allow_zero_in_degree = set_value

    def forward(self, graph, feat, get_attention=False):  # GAT卷积前向传播
        """
        GAT卷积前向传播 - 论文核心注意力机制实现
        计算节点、边的注意力权重，进行消息传递和聚合
        """
        edge_feature = graph.edata['attr']  # 获取边特征
        with graph.local_scope():  # 使用图的局部作用域
            if isinstance(feat, tuple):  # 异构图情况
                src_prefix_shape = feat[0].shape[:-1]  # 源节点特征shape
                dst_prefix_shape = feat[1].shape[:-1]  # 目标节点特征shape
                h_src = self.feat_drop(feat[0])  # 源节点特征dropout
                h_dst = self.feat_drop(feat[1])  # 目标节点特征dropout
                if not hasattr(self, 'fc_src'):  # 使用统一变换
                    feat_src = self.fc(h_src).view(
                        *src_prefix_shape, self.n_heads, self.out_feat)
                    feat_dst = self.fc(h_dst).view(
                        *dst_prefix_shape, self.n_heads, self.out_feat)
                else:  # 使用分离变换
                    feat_src = self.fc_src(h_src).view(
                        *src_prefix_shape, self.n_heads, self.out_feat)
                    feat_dst = self.fc_dst(h_dst).view(
                        *dst_prefix_shape, self.n_heads, self.out_feat)
            else:  # 同构图情况
                src_prefix_shape = dst_prefix_shape = feat.shape[:-1]  # 统一特征shape
                h_src = h_dst = self.feat_drop(feat)  # 特征dropout
                feat_src = feat_dst = self.fc(h_src).view(  # 线性变换并重塑为多头形式
                    *src_prefix_shape, self.n_heads, self.out_feat)
                if graph.is_block:  # 如果是块图（用于采样）
                    feat_dst = feat_src[:graph.number_of_dst_nodes()]  # 截取目标节点特征
                    h_dst = h_dst[:graph.number_of_dst_nodes()]
                    dst_prefix_shape = (graph.number_of_dst_nodes(),) + dst_prefix_shape[1:]
            edge_prefix_shape = edge_feature.shape[:-1]  # 边特征shape
            # 计算注意力得分 - 论文中的注意力机制
            eh = (feat_src * self.attn_h).sum(-1).unsqueeze(-1)  # 源节点注意力得分
            et = (feat_dst * self.attn_t).sum(-1).unsqueeze(-1)  # 目标节点注意力得分

            # 将注意力得分存储到图中
            graph.srcdata.update({'hs': feat_src, 'eh': eh})  # 源节点数据
            graph.dstdata.update({'et': et})  # 目标节点数据

            # 处理边特征
            feat_edge = self.edge_fc(edge_feature).view(  # 边特征线性变换
                *edge_prefix_shape, self.n_heads, self.out_feat)
            ee = (feat_edge * self.attn_e).sum(-1).unsqueeze(-1)  # 边注意力得分

            # 边注意力计算：源节点 + 边 + 目标节点
            graph.edata.update({'ee': ee})  # 存储边注意力得分
            graph.apply_edges(fn.u_add_e('eh', 'ee', 'ee')) # 源节点 + 边
            graph.apply_edges(fn.e_add_v('ee', 'et', 'e'))  # + 目标节点
            """
            graph.apply_edges(fn.u_add_v('eh', 'et', 'e'))  # 另一种注意力计算方式（注释掉）
            """
            e = self.leaky_relu(graph.edata.pop('e'))  # LeakyReLU激活注意力得分
            graph.edata['a'] = self.attn_drop(edge_softmax(graph, e))  # 注意力权重softmax归一化和dropout
            # 消息传递 - 论文中的信息聚合过程

            graph.update_all(fn.u_mul_e('hs', 'a', 'm'),  # 消息 = 源节点特征 × 注意力权重
                             fn.sum('m', 'hs'))  # 聚合消息

            rst = graph.dstdata['hs'].view(-1, self.n_heads, self.out_feat)  # 重塑聚合结果

            if self.bias is not None:  # 添加偏置
                rst = rst + self.bias.view(
                    *((1,) * len(dst_prefix_shape)), self.n_heads, self.out_feat)

            # 残差连接 - 论文第4.2.2节

            if self.res_fc is not None:  # 如果使用残差连接
                # Use -1 rather than self._num_heads to handle broadcasting
                resval = self.res_fc(h_dst).view(*dst_prefix_shape, -1, self.out_feat)  # 残差变换
                rst = rst + resval  # 添加残差

            if self.concat_out:  # 多头输出处理
                rst = rst.flatten(1)  # 拼接多头输出
            else:
                rst = torch.mean(rst, dim=1)  # 平均多头输出

            if self.norm is not None:  # 归一化
                rst = self.norm(rst)

                # 激活函数
            if self.activation:  # 如果有激活函数
                rst = self.activation(rst)

            if get_attention:  # 如果需要返回注意力权重
                return rst, graph.edata['a']
            else:
                return rst  # 只返回节点表示
