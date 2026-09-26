import unittest
from starpoint_bridge.pair_schedule import schedule,roots

class ScheduleTests(unittest.TestCase):
    def simulate(self,n,success,initial=()):
        edges=list(initial); seen=[]
        for i,j,stage in schedule(n,'adjacent',edges):
            self.assertNotIn((i,j),[(a,b) for a,b,_ in seen])
            seen.append((i,j,stage))
            if (i,j) in success: edges.append((i,j))
        return edges,seen

    def test_ordered_chain_needs_no_global_search(self):
        edges,seen=self.simulate(8,{(i,i+1) for i in range(7)})
        self.assertEqual(len(set(roots(8,edges))),1)
        self.assertTrue(all(s=='有序匹配' for _,_,s in seen))

    def test_bridges_two_clusters_and_stops(self):
        edges,seen=self.simulate(6,{(0,1),(1,2),(3,4),(4,5),(0,3)})
        self.assertEqual(seen[-1],(0,3,'全局补配'))
        self.assertEqual(len(set(roots(6,edges))),1)

    def test_out_of_order_image_gets_global_retry(self):
        edges,seen=self.simulate(6,{(0,1),(1,2),(2,3),(3,4),(0,5)})
        self.assertIn((0,5,'全局补配'),seen)
        self.assertEqual(len(set(roots(6,edges))),1)

    def test_existing_control_point_pair_is_not_repeated(self):
        _,seen=self.simulate(4,set(),[(0,1)])
        self.assertNotIn((0,1),[(a,b) for a,b,_ in seen])

    def test_failures_exhaust_unique_pairs(self):
        _,seen=self.simulate(6,set())
        self.assertEqual(len(seen),15)
