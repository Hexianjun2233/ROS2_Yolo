#!/usr/bin/env python3
"""
ROS2 Service Client Node - Requests the sum of two integers.
"""
import sys
import rclpy
from rclpy.node import Node
from my_service_interfaces.srv import AddTwoInts


class AddTwoIntsClient(Node):
    """Client node that sends two integers and receives their sum."""

    def __init__(self):
        super().__init__('add_two_ints_client')
        self.cli = self.create_client(AddTwoInts, 'add_two_ints')

        # Wait for the service to become available
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for service to become available...')
        self.get_logger().info('Service found, ready to send request.')

    def send_request(self, a, b):
        """Send an AddTwoInts request and return the response."""
        request = AddTwoInts.Request()
        request.a = a
        request.b = b
        self.get_logger().info(f'Sending request: {a} + {b}')
        future = self.cli.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()


def main(args=None):
    rclpy.init(args=args)
    client = AddTwoIntsClient()

    # Parse command-line arguments or use defaults
    a = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    response = client.send_request(a, b)
    client.get_logger().info(f'Result: {a} + {b} = {response.sum}')

    client.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
