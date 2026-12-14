from __future__ import annotations


class Node:
    """双向链表节点：必须同时存 key 和 val（淘汰尾节点时需要用 key 删哈希表！）"""

    def __init__(self, key: int = 0, val: int = 0) -> None:
        self.key = key
        self.val = val
        self.prev: Node | None = None
        self.next: Node | None = None


class LRUCache:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.cache: dict[int, Node] = {}  # key -> Node 对象地址，O(1) 定位
        # 虚拟头尾哨兵节点，初始互相牵手：[head] <==> [tail]
        self.head = Node()
        self.tail = Node()
        self.head.next = self.tail
        self.tail.prev = self.head

    def _remove(self, node: Node) -> None:
        """
        TODO 1（2 行）：把 node 从双向链表当前位置摘下来。
        """
        # 你的代码写在这里
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_to_front(self, node: Node) -> None:
        """
        TODO 2（5 行）：把 node 插到 self.head 正后方（成为最新节点）。
        口诀：先记 first = self.head.next，再牵好 node 的 prev/next，最后改 head.next 和 first.prev。
        """
        # 你的代码写在这里
        first = self.head.next
        node.prev = self.head
        node.next = first
        self.head.next = node
        first.prev = node

    def get(self, key: int) -> int:
        """
        TODO 3（6 行）：
        1. 如果 key 不在 self.cache 里，返回 -1；
        2. 否则取出 node = self.cache[key]，先 _remove(node) 再 _add_to_front(node) 刷新为最新；
        3. 返回 node.val。
        """
        # 你的代码写在这里
        if key not in self.cache:
            return -1

        node = self.cache[key]
        self._remove(node)
        self._add_to_front(node)

        return node.val


    def put(self, key: int, value: int) -> None:
        """
        TODO 4（12 行左右，注意“key 已存在时只需更新值并移到头部”的经典边界！）：
        1. 如果 key 已在 self.cache 中：
           - 取出 node = self.cache[key]
           - 更新 node.val = value
           - 先 _remove(node) 再 _add_to_front(node) 移到头部
           - return 结束（注意不要重复新建节点或误删容量！）
        2. 如果 key 不在 self.cache 中：
           - 新建 node = Node(key, value)
           - 存入 self.cache[key] = node，并 _add_to_front(node)
           - 如果 len(self.cache) > self.capacity：
               * 取最旧节点 lru = self.tail.prev
               * 调用 self._remove(lru)
               * 从哈希表删除 del self.cache[lru.key]
        """
        # 你的代码写在这里
        if key in self.cache:
            node = self.cache[key]
            node.val = value
            self._remove(node)
            self._add_to_front(node)
            return
        else:
            node = Node(key, value)
            self.cache[key] = node
            self._add_to_front(node)
            if len(self.cache) > self.capacity:
                lru = self.tail.prev
                self._remove(lru)
                del self.cache[lru.key]


def run_tests() -> None:
    # 对应 LeetCode 146 官方经典用例 + 更新已有 key 边界用例
    lru = LRUCache(2)
    lru.put(1, 10)
    lru.put(2, 20)
    assert lru.get(1) == 10           # 链表: [1, 2]
    lru.put(3, 30)                    # 超容淘汰最旧的 2 -> 链表: [3, 1]
    assert lru.get(2) == -1
    lru.put(1, 100)                   # 更新已有 key=1 的值并刷新为最新 -> 链表: [1, 3]
    assert lru.get(1) == 100
    lru.put(4, 40)                    # 超容应淘汰 3（而不是刚更新过的 1！）-> 链表: [4, 1]
    assert lru.get(3) == -1
    assert lru.get(1) == 100
    assert lru.get(4) == 40
    print("✅ 全部 LRU 单元测试通过！这份 LRUCache 类直接粘到力扣 146 即可一次 AC！")


if __name__ == "__main__":
    run_tests()