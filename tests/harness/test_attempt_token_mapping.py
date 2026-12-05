from agency.harness.clients.host_services_client import HostServicesClient


def test_local_token_maps_to_current_host_attempt():
    client = HostServicesClient("/tmp/nonexistent-agency-local-token.sock")
    try:
        client.register_attempt_token("host-attempt-2", local_token="process-attempt-1")
        assert client.validate_token("process-attempt-1") is True
        assert client.validate_token("host-attempt-2") is False
        assert client._attempt_headers("process-attempt-1") == {
            "X-Agency-Attempt-Token": "host-attempt-2"
        }
        assert client.clear_attempt_token("host-attempt-2") is True
        assert client.validate_token("process-attempt-1") is False
    finally:
        client.close()
