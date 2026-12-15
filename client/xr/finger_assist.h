// Corrects the index finger, thumb and middle finger of camera tracked hands with the controller's touch sensors.
#pragma once

#include <algorithm>
#include <cmath>
#include <array>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <openxr/openxr.h>

namespace xr
{

enum class thumb_surface
{
	none,
	hovering,
	thumbrest,
	thumbstick,
	button,
};

struct finger_sensors
{
	bool valid = false;         // the controller is reporting its sensors
	bool trigger_touch = false; // index finger is on the trigger
	bool trigger_near = false;  // index finger is close to the trigger
	bool has_curl = false;      // the controller measures how far the index is from the trigger
	float curl = 0;             // 0: index pointed, 1: flat on the trigger
	float slide = 0;            // 0: flat on the trigger, 1: fully drawn back
	float pull = 0;             // trigger value
	float grip = 0;             // squeeze value
	thumb_surface thumb = thumb_surface::none;
	float thumbrest_force = 0;
};

// One instance per hand
class finger_assist
{
	static constexpr float time_constant = 0.07f; // seconds, smoothing of the transitions

	struct finger
	{
		float weight = 0; // 0: cameras only, 1: sensors only
		glm::vec3 bend{}; // flexion in degrees of the three moving joints

		void update(float target_weight, const glm::vec3 & target_bend, float alpha)
		{
			// Coming from the cameras, don't sweep through a stale pose
			if (weight < 0.01f)
				bend = target_bend;
			else if (target_weight > 0)
				bend = glm::mix(bend, target_bend, alpha);
			weight = glm::mix(weight, target_weight, alpha);
		}
	};

	finger index;
	finger thumb;
	finger middle;
	XrTime last_time = 0;

	static glm::vec3 vec(const XrVector3f & v)
	{
		return {v.x, v.y, v.z};
	}
	static glm::quat quat(const XrQuaternionf & q)
	{
		return glm::quat(q.w, q.x, q.y, q.z);
	}

	// chain goes from the parent of the first joint to the tip.
	// Joints [first_bent, first_bent + count) take the sensor pose, others keep their angle
	template <typename Joints, size_t N>
	static void pose(Joints & joints, const std::array<int, N> & chain, size_t first_bent, size_t count, const finger & f)
	{
		if (f.weight < 0.01f)
			return;

		glm::quat old_parent = quat(joints[chain[0]].first.pose.orientation);
		glm::vec3 old_parent_position = vec(joints[chain[0]].first.pose.position);
		glm::quat new_parent = old_parent;
		glm::vec3 new_parent_position = old_parent_position;

		for (size_t i = 1; i < N; ++i)
		{
			auto & location = joints[chain[i]].first;
			const glm::quat old_orientation = quat(location.pose.orientation);
			const glm::vec3 old_position = vec(location.pose.position);

			glm::quat local = glm::inverse(old_parent) * old_orientation;
			const glm::vec3 offset = glm::inverse(old_parent) * (old_position - old_parent_position);

			if (i >= first_bent and i < first_bent + count)
			{
				// OpenXR joints: -Z towards the tip, +Y out of the back of the hand
				const glm::quat target = glm::angleAxis(glm::radians(-f.bend[i - first_bent]), glm::vec3(1, 0, 0));
				local = glm::slerp(local, target, f.weight);
			}

			const glm::quat orientation = glm::normalize(new_parent * local);
			const glm::vec3 position = new_parent_position + new_parent * offset;
			location.pose.orientation = {orientation.x, orientation.y, orientation.z, orientation.w};
			location.pose.position = {position.x, position.y, position.z};

			old_parent = old_orientation;
			old_parent_position = old_position;
			new_parent = orientation;
			new_parent_position = position;
		}
	}

public:
	template <typename Joints>
	void apply(Joints & joints, const finger_sensors & sensors, bool holding, XrTime time)
	{
		if (not holding or not sensors.valid)
		{
			index = {};
			thumb = {};
			middle = {};
			last_time = 0;
			return;
		}

		const float dt = last_time ? std::max(0.f, (time - last_time) * 1e-9f) : 0.f;
		const float alpha = last_time ? dt / (time_constant + dt) : 1.f;
		last_time = std::max(last_time, time);

		const glm::vec3 resting(20, 30, 15);
		if (sensors.has_curl)
		{
			// Follows the measured distance from the trigger, all the way out to pointing
			glm::vec3 bend = resting * (sensors.trigger_touch ? 1.f : std::clamp(sensors.curl, 0.f, 1.f));
			if (sensors.trigger_touch)
				bend += sensors.slide * glm::vec3(10, 30, 25) + sensors.pull * glm::vec3(35, 30, 20);
			index.update(1, bend, alpha);
		}
		else if (sensors.trigger_touch)
			index.update(1, resting + sensors.pull * glm::vec3(35, 30, 20), alpha);
		else if (not sensors.trigger_near)
			index.update(1, glm::vec3(0), alpha);
		else
			index.update(0, index.bend, alpha);

		// Third thumb value is unused: the thumb only has two joints to bend
		glm::vec3 thumb_bend(0);
		switch (sensors.thumb)
		{
			case thumb_surface::none:
				break;
			case thumb_surface::hovering:
				thumb_bend = {12, 18, 0};
				break;
			case thumb_surface::thumbrest:
				thumb_bend = glm::vec3(15, 20, 0) + sensors.thumbrest_force * glm::vec3(20, 25, 0);
				break;
			case thumb_surface::thumbstick:
				thumb_bend = {20, 30, 0};
				break;
			case thumb_surface::button:
				thumb_bend = {30, 40, 0};
				break;
		}
		thumb.update(1, thumb_bend, alpha);

		// Any pressure on the grip takes over the middle finger. Flexion in degrees of the three joints
		// when wrapped round the handle (first pressure) and in a full fist
		constexpr glm::vec3 middle_wrapped(55, 70, 45);
		constexpr glm::vec3 middle_fist(85, 100, 65);
		if (sensors.grip > 0.01f)
			middle.update(1, glm::mix(middle_wrapped, middle_fist, std::sqrt(std::min(sensors.grip, 1.f))), alpha);
		else
			middle.update(0, middle.bend, alpha);

		pose(joints,
		     std::array{int(XR_HAND_JOINT_WRIST_EXT), int(XR_HAND_JOINT_INDEX_METACARPAL_EXT), int(XR_HAND_JOINT_INDEX_PROXIMAL_EXT), int(XR_HAND_JOINT_INDEX_INTERMEDIATE_EXT), int(XR_HAND_JOINT_INDEX_DISTAL_EXT), int(XR_HAND_JOINT_INDEX_TIP_EXT)},
		     2,
		     3,
		     index);
		pose(joints,
		     std::array{int(XR_HAND_JOINT_WRIST_EXT), int(XR_HAND_JOINT_THUMB_METACARPAL_EXT), int(XR_HAND_JOINT_THUMB_PROXIMAL_EXT), int(XR_HAND_JOINT_THUMB_DISTAL_EXT), int(XR_HAND_JOINT_THUMB_TIP_EXT)},
		     2,
		     2,
		     thumb);
		pose(joints,
		     std::array{int(XR_HAND_JOINT_WRIST_EXT), int(XR_HAND_JOINT_MIDDLE_METACARPAL_EXT), int(XR_HAND_JOINT_MIDDLE_PROXIMAL_EXT), int(XR_HAND_JOINT_MIDDLE_INTERMEDIATE_EXT), int(XR_HAND_JOINT_MIDDLE_DISTAL_EXT), int(XR_HAND_JOINT_MIDDLE_TIP_EXT)},
		     2,
		     3,
		     middle);
	}
};

} // namespace xr
