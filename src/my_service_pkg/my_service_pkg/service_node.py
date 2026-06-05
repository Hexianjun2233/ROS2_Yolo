#!/usr/bin/env python3
"""
ROS2 Service Server Node - Adds two integers.
"""
import rclpy
from rclpy.node import Node
from my_service_interfaces.srv import AddTwoInts


class AddTwoIntsServer(Node):
    """Service node that receives two integers and returns their sum."""

    def __init__(self):
        super().__init__('add_two_ints_server')
        self.srv = self.create_service(
            AddTwoInts, 'add_two_ints', self.add_two_ints_callback
        )
        self.get_logger().info('AddTwoInts service server is ready.')

    def add_two_ints_callback(self, request, response):
        """Handle incoming service requests."""
        response.sum = request.a + request.b
        self.get_logger().info(
            f'Received: {request.a} + {request.b} = {response.sum}'
        )
        return response


def main(args=None):
    rclpy.init(args=args)
    node = AddTwoIntsServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Server shutting down.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
