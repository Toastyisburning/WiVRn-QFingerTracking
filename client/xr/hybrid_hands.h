// Hybrid hands: finger pose from camera hand tracking, wrist position from the held controller.
#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <openxr/openxr.h>

namespace xr
{

// One instance per hand. Moves the whole optical hand rigidly so that its wrist
// keeps a smoothed, learned offset from the controller grip pose.
class wrist_anchor
{
	static constexpr float engage_distance = 0.18f;  // metres, grip to wrist
	static constexpr float release_distance = 0.25f; // above this the hand is not on the controller
	static constexpr float time_constant = 1.f;      // seconds, offset smoothing

	bool engaged = false;
	bool learned = false; // an offset has been measured at least once
	glm::vec3 offset_position{};
	glm::quat offset_orientation{1, 0, 0, 0};
	XrTime last_time = 0;

	static glm::vec3 vec(const XrVector3f & v)
	{
		return {v.x, v.y, v.z};
	}
	static glm::quat quat(const XrQuaternionf & q)
	{
		return glm::quat(q.w, q.x, q.y, q.z);
	}
	static XrVector3f xr_vec(const glm::vec3 & v)
	{
		return {v.x, v.y, v.z};
	}

public:
	// An offset was measured while the hand held the controller
	bool has_offset() const
	{
		return learned;
	}

	// Where the controller grip would be if the hand is at this wrist pose
	XrPosef grip_from_wrist(const XrPosef & wrist) const
	{
		const glm::quat grip_orientation = glm::normalize(quat(wrist.orientation) * glm::inverse(offset_orientation));
		const glm::vec3 grip_position = vec(wrist.position) - grip_orientation * offset_position;
		return {{grip_orientation.x, grip_orientation.y, grip_orientation.z, grip_orientation.w}, xr_vec(grip_position)};
	}

	// true while the hand is on the controller
	bool holding() const
	{
		return engaged;
	}

	// joints: array of pair<XrHandJointLocationEXT, XrHandJointVelocityEXT>,
	// located in the same base space and at the same time as grip
	template <typename Joints>
	void apply(Joints & joints, const XrSpaceLocation & grip, const XrSpaceVelocity & grip_velocity, XrTime time)
	{
		const XrSpaceLocationFlags needed = XR_SPACE_LOCATION_POSITION_VALID_BIT |
		                                    XR_SPACE_LOCATION_POSITION_TRACKED_BIT |
		                                    XR_SPACE_LOCATION_ORIENTATION_VALID_BIT |
		                                    XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
		const auto & wrist = joints[XR_HAND_JOINT_WRIST_EXT].first;
		const XrSpaceLocationFlags wrist_needed = XR_SPACE_LOCATION_POSITION_VALID_BIT |
		                                          XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;

		if ((grip.locationFlags & needed) != needed or (wrist.locationFlags & wrist_needed) != wrist_needed)
		{
			engaged = false;
			return;
		}

		const glm::vec3 grip_position = vec(grip.pose.position);
		const glm::quat grip_orientation = quat(grip.pose.orientation);
		const glm::quat to_grip = glm::inverse(grip_orientation);

		const glm::vec3 wrist_position = vec(wrist.pose.position);
		const glm::quat wrist_orientation = quat(wrist.pose.orientation);
		const glm::vec3 relative_position = to_grip * (wrist_position - grip_position);
		const glm::quat relative_orientation = to_grip * wrist_orientation;

		const float distance = glm::length(relative_position);
		if (distance > (engaged ? release_distance : engage_distance))
		{
			engaged = false;
			return;
		}

		const float dt = (time - last_time) * 1e-9f;
		if (not engaged or dt > 0.5f or dt < -0.5f)
		{
			offset_position = relative_position;
			offset_orientation = relative_orientation;
			engaged = true;
			learned = true;
			last_time = time;
		}
		else if (dt > 0)
		{
			// Predictions for several times can arrive out of order: only learn going forward
			const float alpha = dt / (time_constant + dt);
			offset_position = glm::mix(offset_position, relative_position, alpha);
			offset_orientation = glm::slerp(offset_orientation, relative_orientation, alpha);
			last_time = time;
		}

		const glm::vec3 target_position = grip_position + grip_orientation * offset_position;
		const glm::quat target_orientation = glm::normalize(grip_orientation * offset_orientation);
		const glm::quat rotation = glm::normalize(target_orientation * glm::inverse(wrist_orientation));

		const bool has_linear = grip_velocity.velocityFlags & XR_SPACE_VELOCITY_LINEAR_VALID_BIT;
		const bool has_angular = grip_velocity.velocityFlags & XR_SPACE_VELOCITY_ANGULAR_VALID_BIT;

		for (auto & [location, velocity]: joints)
		{
			const glm::vec3 position = target_position + rotation * (vec(location.pose.position) - wrist_position);
			const glm::quat orientation = glm::normalize(rotation * quat(location.pose.orientation));
			location.pose.position = xr_vec(position);
			location.pose.orientation = {orientation.x, orientation.y, orientation.z, orientation.w};

			// The hand now moves with the controller, so it takes the controller's velocity
			if (has_linear and has_angular)
			{
				const glm::vec3 angular = vec(grip_velocity.angularVelocity);
				velocity.linearVelocity = xr_vec(vec(grip_velocity.linearVelocity) + glm::cross(angular, position - grip_position));
				velocity.angularVelocity = grip_velocity.angularVelocity;
				velocity.velocityFlags = XR_SPACE_VELOCITY_LINEAR_VALID_BIT | XR_SPACE_VELOCITY_ANGULAR_VALID_BIT;
			}
		}
	}
};

// Pose of `pose` in the frame of `grip`
inline XrPosef pose_relative_to(const XrPosef & grip, const XrPosef & pose)
{
	const glm::quat g(grip.orientation.w, grip.orientation.x, grip.orientation.y, grip.orientation.z);
	const glm::quat q(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
	const glm::vec3 p = glm::inverse(g) * (glm::vec3(pose.position.x, pose.position.y, pose.position.z) - glm::vec3(grip.position.x, grip.position.y, grip.position.z));
	const glm::quat r = glm::normalize(glm::inverse(g) * q);
	return {{r.x, r.y, r.z, r.w}, {p.x, p.y, p.z}};
}

// Inverse of pose_relative_to
inline XrPosef pose_from_relative(const XrPosef & grip, const XrPosef & relative)
{
	const glm::quat g(grip.orientation.w, grip.orientation.x, grip.orientation.y, grip.orientation.z);
	const glm::quat q(relative.orientation.w, relative.orientation.x, relative.orientation.y, relative.orientation.z);
	const glm::vec3 p = glm::vec3(grip.position.x, grip.position.y, grip.position.z) + g * glm::vec3(relative.position.x, relative.position.y, relative.position.z);
	const glm::quat r = glm::normalize(g * q);
	return {{r.x, r.y, r.z, r.w}, {p.x, p.y, p.z}};
}

} // namespace xr
