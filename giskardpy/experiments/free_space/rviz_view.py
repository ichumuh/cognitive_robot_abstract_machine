"""Shows a run in RViz: the world with VizMarkerPublisher, and the guidance with a few own markers."""
from __future__ import annotations
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.qos import DurabilityPolicy, QoSProfile
from semantic_digital_twin.adapters.ros.visualization.viz_marker import VizMarkerPublisher
from visualization_msgs.msg import Marker, MarkerArray

GUIDANCE_TOPIC = "/free_space/guidance"
TICK_SECONDS = 0.05
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class RvizView:
    """
    Publishes one run in real time.

    Every run gets its own node, because stopping a VizMarkerPublisher leaves its
    latched publisher behind, which would show an old world to a late RViz.
    """

    def __init__(self, world, goal, title):
        if not rclpy.ok():
            rclpy.init()
        self.world, self.goal, self.title = world, goal, title
        self.path, self.trail = None, []
        self.node = rclpy.create_node("free_space_view")
        self._clear_world_markers()
        self.world_view = VizMarkerPublisher(_world=world, node=self.node)
        self.frame = self.world_view.tf_publisher.frame_names.assign(world.root)
        self.guidance = self.node.create_publisher(MarkerArray, GUIDANCE_TOPIC, LATCHED)
        self.next_tick = None

    def _clear_world_markers(self):
        """Waits for RViz, then removes what an earlier run or scene left in it."""
        topic = VizMarkerPublisher.topic_name
        publisher = self.node.create_publisher(MarkerArray, topic, LATCHED)
        told, started = False, time.perf_counter()
        while publisher.get_subscription_count() == 0:
            if not told and time.perf_counter() - started > 2:
                print(f"waiting for RViz: no subscriber on {topic}", flush=True)
                told = True
            time.sleep(0.1)
        publisher.publish(MarkerArray(markers=[Marker(action=Marker.DELETEALL)]))
        time.sleep(0.5)
        self.node.destroy_publisher(publisher)

    def show_start(self, tip, path=None, seconds=2.0):
        """Shows the start for a while. The tf is repeated, since it is not latched."""
        self.path = path
        print(f"showing {self.title}, fixed frame: {self.frame}", flush=True)
        for _ in range(int(seconds / 0.1)):
            self.world.notify_state_change()
            self.show(tip)
            time.sleep(0.1)
        self.next_tick = time.perf_counter()

    def push(self, tip):
        """Ends the trail, so that the jump is not drawn as a motion."""
        self.trail.append(None)
        self.show(tip)

    def tick(self, tip, target=None):
        self.show(tip, target)
        self.next_tick += TICK_SECONDS
        delay = self.next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.next_tick = time.perf_counter()

    def show(self, tip, target=None):
        self.trail.append(np.array(tip))
        # the first marker removes the previous ones, so each message is complete
        markers = [Marker(action=Marker.DELETEALL)]
        goal = self._marker(1, Marker.SPHERE, (0.1, 0.9, 0.2), (0.04, 0.04, 0.04))
        goal.pose.position = self._point(self.goal)
        markers.append(goal)
        if self.path is not None:
            path = self._marker(2, Marker.LINE_STRIP, (0.1, 0.4, 1.0), (0.008, 0.0, 0.0))
            path.points = [self._point(p) for p in self.path]
            markers.append(path)
        segments = [(a, b) for a, b in zip(self.trail, self.trail[1:]) if a is not None and b is not None]
        if segments:
            trail = self._marker(3, Marker.LINE_LIST, (1.0, 0.5, 0.0), (0.012, 0.0, 0.0))
            trail.points = [self._point(p) for segment in segments for p in segment]
            markers.append(trail)
        if target is not None:
            offset = np.asarray(target) - tip
            distance = np.linalg.norm(offset)
            if distance > 1e-6:
                arrow = self._marker(4, Marker.ARROW, (0.9, 0.0, 0.9), (0.012, 0.025, 0.03))
                end = tip + offset / distance * min(distance, 0.15)
                arrow.points = [self._point(tip), self._point(end)]
                markers.append(arrow)
        text = self._marker(5, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0), (0.0, 0.0, 0.08))
        text.pose.position = Point(x=0.6, y=0.0, z=1.9)
        text.text = self.title
        markers.append(text)
        self.guidance.publish(MarkerArray(markers=markers))

    def close(self, outcome):
        self.title += f": {outcome}"
        self.show(next(p for p in reversed(self.trail) if p is not None))
        print(self.title, flush=True)
        time.sleep(2.0)
        self.world_view.stop()
        self.node.destroy_node()

    def _marker(self, marker_id, kind, color, scale):
        marker = Marker(type=kind, action=Marker.ADD, id=marker_id, ns="guidance")
        marker.header.frame_id = self.frame
        marker.frame_locked = True
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = scale
        marker.color.r, marker.color.g, marker.color.b = color
        marker.color.a = 1.0
        return marker

    @staticmethod
    def _point(p):
        return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
