/*
 * WiVRn VR streaming
 * Copyright (C) 2022  Guillaume Meunier <guillaume.meunier@centraliens.net>
 * Copyright (C) 2022  Patrick Nicolas <patricknicolas@laposte.net>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "application.h"
#include "stream.h"
#include "utils/overloaded.h"
#include "wivrn_packets.h"
#include "xr/body_tracker.h"
#include "xr/face_tracker.h"
#include "xr/fb_body_tracker.h"
#include "xr/finger_assist.h"
#include "xr/hybrid_hands.h"
#include "xr/to_string.h"
#include <glm/gtc/quaternion.hpp>
#include <magic_enum.hpp>
#include <magic_enum_containers.hpp>
#include <map>
#include <ranges>
#include <spdlog/spdlog.h>
#include <thread>

namespace
{

from_headset::tracking::pose locate_space(device_id device, XrSpace space, XrSpace reference, XrTime time)
{
	XrSpaceVelocity velocity{
	        .type = XR_TYPE_SPACE_VELOCITY,
	};

	XrSpaceLocation location{
	        .type = XR_TYPE_SPACE_LOCATION,
	        .next = &velocity,
	};

	auto res = xrLocateSpace(space, reference, time, &location);

	if (XR_SUCCEEDED(res))
		return {
		        .pose = location.pose,
		        .linear_velocity = velocity.linearVelocity,
		        .angular_velocity = velocity.angularVelocity,
		        .device = device,
		        .flags = from_headset::to_pose_flags(location.locationFlags, velocity.velocityFlags),
		};
	spdlog::warn("xrLocateSpace failed for {}: {}", magic_enum::enum_name(device), xr::to_string(res));
	return {.device = device};
}

from_headset::tracking::pose make_eye_gaze_view_relative(
        const from_headset::tracking::pose & gaze_pose,
        const from_headset::tracking::pose & view_pose)
{
	glm::quat gaze_quat(
	        gaze_pose.pose.orientation.w,
	        gaze_pose.pose.orientation.x,
	        gaze_pose.pose.orientation.y,
	        gaze_pose.pose.orientation.z);
	const glm::quat view_quat(
	        view_pose.pose.orientation.w,
	        view_pose.pose.orientation.x,
	        view_pose.pose.orientation.y,
	        view_pose.pose.orientation.z);
	gaze_quat = glm::conjugate(view_quat) * gaze_quat;

	using flags = from_headset::pose_flags;
	return {
	        .pose = {
	                .orientation = {
	                        .x = gaze_quat.x,
	                        .y = gaze_quat.y,
	                        .z = gaze_quat.z,
	                        .w = gaze_quat.w,
	                },
	        },
	        .device = gaze_pose.device,
	        .flags = uint8_t(gaze_pose.flags & view_pose.flags & ~(flags::linear_velocity_valid | flags::angular_velocity_valid)),
	};
}

class locate_spaces_functor
{
	std::vector<XrSpaceLocationData> locations;
	std::vector<XrSpaceVelocityData> velocities;
	std::vector<wivrn::device_id> devices;
	std::vector<XrSpace> spaces;
	XrSpace reference;
	PFN_xrLocateSpaces locate_spaces = nullptr;

public:
	locate_spaces_functor(xr::instance & instance, XrSpace reference) :
	        reference(reference)
	{
		try
		{
			if (instance.get_api_version() >= XR_MAKE_VERSION(1, 1, 0))
				locate_spaces = instance.get_proc<PFN_xrLocateSpaces>("xrLocateSpaces");
			else
				locate_spaces = instance.get_proc<PFN_xrLocateSpacesKHR>("xrLocateSpacesKHR");
		}
		catch (std::exception & e)
		{
			spdlog::warn("Failed to load xrLocateSpaces function, fallback to xrLocateSpace");
		}
	}

	void add_space(wivrn::device_id device, XrSpace space, XrTime t, std::vector<from_headset::tracking::pose> & out)
	{
		if (locate_spaces)
		{
			// store, will be located later
			devices.push_back(device);
			spaces.push_back(space);
		}
		else
			out.push_back(locate_space(device, space, reference, t));
	}

	void resolve(
	        xr::session & session,
	        XrTime t,
	        std::vector<from_headset::tracking::pose> & out)
	{
		assert(devices.size() == spaces.size());
		if (devices.empty())
			return;
		if (locate_spaces)
		{
			locations.resize(spaces.size());
			velocities.resize(spaces.size());
			XrSpaceVelocities spc_velocities{
			        .type = XR_TYPE_SPACE_VELOCITIES,
			        .velocityCount = uint32_t(velocities.size()),
			        .velocities = velocities.data(),
			};
			XrSpaceLocations spc_locations{
			        .type = XR_TYPE_SPACE_LOCATIONS,
			        .next = &spc_velocities,
			        .locationCount = uint32_t(locations.size()),
			        .locations = locations.data(),
			};
			XrSpacesLocateInfo info{
			        .type = XR_TYPE_SPACES_LOCATE_INFO,
			        .baseSpace = reference,
			        .time = t,
			        .spaceCount = uint32_t(spaces.size()),
			        .spaces = spaces.data(),
			};
			auto res = locate_spaces(session, &info, &spc_locations);
			if (XR_SUCCEEDED(res))
			{
				for (size_t i = 0; i < devices.size(); ++i)
				{
					const auto & location = locations[i];
					const auto & velocity = velocities[i];

					out.push_back({
					        .pose = location.pose,
					        .linear_velocity = velocity.linearVelocity,
					        .angular_velocity = velocity.angularVelocity,
					        .device = devices[i],
					        .flags = from_headset::to_pose_flags(location.locationFlags, velocity.velocityFlags),
					});
				}
			}
			else
				spdlog::warn("xrLocateSpaces failed: {}", xr::to_string(res));
			devices.clear();
			spaces.clear();
		}
	}
};

xr::finger_sensors read_finger_sensors(const std::string & hand)
{
	const std::string input = "/user/hand/" + hand + "/input/";
	xr::finger_sensors res;

	// Which paths exist depends on the interaction profile, inactive ones return nothing
	auto read = [&](const char * path) -> std::optional<float> {
		auto [action, type] = application::get_action(input + path);
		if (not action)
			return {};
		if (type == XR_ACTION_TYPE_BOOLEAN_INPUT)
		{
			if (auto value = application::read_action_bool(action))
				return value->second ? 1.f : 0.f;
		}
		else if (type == XR_ACTION_TYPE_FLOAT_INPUT)
		{
			if (auto value = application::read_action_float(action))
				return value->second;
		}
		return {};
	};
	auto amount = [&](std::initializer_list<const char *> paths) {
		float res = 0;
		for (const char * path: paths)
			res = std::max(res, read(path).value_or(0.f));
		return res;
	};
	auto pressed = [&](std::initializer_list<const char *> paths) {
		return amount(paths) > 0.5f;
	};

	const auto touch = read("trigger/touch");
	if (not touch)
		return res;

	res.valid = true;
	res.trigger_touch = *touch > 0.5f;
	res.trigger_near = pressed({"trigger/proximity", "trigger/proximity_fb", "trigger/proximity_meta"});
	for (const char * path: {"trigger_curl/value", "trigger/curl_fb", "trigger/curl_meta"})
	{
		if (auto curl = read(path))
		{
			res.has_curl = true;
			res.curl = std::max(res.curl, *curl);
		}
	}
	res.slide = amount({"trigger_slide/value", "trigger/slide_fb", "trigger/slide_meta"});
	res.pull = amount({"trigger/value"});
	res.grip = amount({"squeeze/value"});
	res.thumbrest_force = amount({"thumbrest/force"});

	if (pressed({"a/touch", "b/touch", "x/touch", "y/touch"}))
		res.thumb = xr::thumb_surface::button;
	else if (pressed({"thumbstick/touch"}))
		res.thumb = xr::thumb_surface::thumbstick;
	else if (pressed({"thumbrest/touch"}) or res.thumbrest_force > 0.01f)
		res.thumb = xr::thumb_surface::thumbrest;
	else if (pressed({"thumb_resting_surfaces/proximity", "thumb_fb/proximity_fb", "thumb_meta/proximity_meta"}))
		res.thumb = xr::thumb_surface::hovering;

	return res;
}

bool touch_family(interaction_profile profile)
{
	const auto name = magic_enum::enum_name(profile);
	return name.starts_with("meta_touch") or name.starts_with("oculus_touch");
}

int hand_of(device_id device)
{
	switch (device)
	{
		case device_id::LEFT_GRIP:
		case device_id::LEFT_AIM:
		case device_id::LEFT_PALM:
		case device_id::LEFT_PINCH_POSE:
		case device_id::LEFT_POKE:
			return 0;
		case device_id::RIGHT_GRIP:
		case device_id::RIGHT_AIM:
		case device_id::RIGHT_PALM:
		case device_id::RIGHT_PINCH_POSE:
		case device_id::RIGHT_POKE:
			return 1;
		default:
			return -1;
	}
}

// What is kept about a hand whose controller the headset considers put down
struct held_controller
{
	interaction_profile last_controller = interaction_profile::none;
	bool stand_in = false;
	std::map<device_id, XrPosef> relative_to_grip;
};

} // namespace

static from_headset::hand_tracking locate_hands(
        xr::hand_tracker & tracker,
        XrSpace space,
        XrTime now,
        XrTime time,
        XrSpace grip,
        xr::wrist_anchor * anchor,
        xr::finger_assist & fingers)
{
	using hand_id = from_headset::hand_tracking::hand_id;
	auto located = tracker.locate(space, time);

	from_headset::hand_tracking res{
	        .production_timestamp = now,
	        .timestamp = time,
	        .hand = tracker.hand() == XR_HAND_LEFT_EXT ? hand_id::left : hand_id::right,
	};

	if (located.data_source == XR_HAND_TRACKING_DATA_SOURCE_CONTROLLER_EXT)
		res.hand = tracker.hand() == XR_HAND_LEFT_EXT
		                   ? hand_id::left_controller
		                   : hand_id::right_controller;

	if (located.joints)
	{
		if (anchor and grip)
		{
			XrSpaceVelocity velocity{.type = XR_TYPE_SPACE_VELOCITY};
			XrSpaceLocation location{.type = XR_TYPE_SPACE_LOCATION, .next = &velocity};
			if (XR_SUCCEEDED(xrLocateSpace(grip, space, time, &location)))
			{
				anchor->apply(*located.joints, location, velocity, time);
				const auto sensors = read_finger_sensors(tracker.hand() == XR_HAND_LEFT_EXT ? "left" : "right");
				fingers.apply(*located.joints, sensors, anchor->holding(), time);
			}
		}

		const auto & joints = *located.joints;
		auto & poses = res.joints.emplace();
		for (int i = 0; i < XR_HAND_JOINT_COUNT_EXT; i++)
		{
			const auto & joint = joints[i];
			poses[i] = {
			        .position = joint.first.pose.position,
			        .orientation = pack(joint.first.pose.orientation),
			        .linear_velocity = joint.second.linearVelocity,
			        .angular_velocity = joint.second.angularVelocity,
			        .radius = uint16_t(joint.first.radius * 10'000),
			        .flags = from_headset::to_pose_flags(joint.first.locationFlags, joint.second.velocityFlags),
			};
		}
	}

	return res;
}

template <typename T>
static T & from_pool(std::vector<T> & container, std::vector<T> & pool)
{
	if (pool.empty())
		return container.emplace_back();
	auto & result = container.emplace_back(std::move(pool.back()));
	pool.pop_back();
	return result;
}

static xr::spaces device_to_space(device_id id)
{
	switch (id)
	{
		case device_id::HEAD:
			return xr::spaces::view;
		case device_id::EYE_GAZE:
			return xr::spaces::eye_gaze;
		case device_id::LEFT_AIM:
			return xr::spaces::aim_left;
		case device_id::LEFT_GRIP:
			return xr::spaces::grip_left;
		case device_id::LEFT_PALM:
			return xr::spaces::palm_left;
		case device_id::LEFT_PINCH_POSE:
			return xr::spaces::pinch_left;
		case device_id::LEFT_POKE:
			return xr::spaces::poke_left;
		case device_id::RIGHT_AIM:
			return xr::spaces::aim_right;
		case device_id::RIGHT_GRIP:
			return xr::spaces::grip_right;
		case device_id::RIGHT_PALM:
			return xr::spaces::palm_right;
		case device_id::RIGHT_PINCH_POSE:
			return xr::spaces::pinch_right;
		case device_id::RIGHT_POKE:
			return xr::spaces::poke_right;
		default:
			assert(false);
			__builtin_unreachable();
	}
}

void scenes::stream::tracking()
{
#ifdef __ANDROID__
	// Runtime may use JNI and needs the thread to be attached
	application::instance().setup_jni();
#endif

	magic_enum::containers::array<device_id, XrSpace> spaces{};

	const auto & config = application::get_config();
	const bool eye_gaze_enabled = config.check_feature(feature::eye_gaze);

	{
		std::vector ids{
		        device_id::HEAD,
		        device_id::LEFT_AIM,
		        device_id::LEFT_GRIP,
		        device_id::LEFT_PALM,
		        device_id::RIGHT_AIM,
		        device_id::RIGHT_GRIP,
		        device_id::RIGHT_PALM,
		};
		if (instance.has_extension(XR_EXT_HAND_INTERACTION_EXTENSION_NAME))
		{
			spdlog::info("Adding hand_interaction poses to device list");
			ids.insert(ids.end(), {device_id::LEFT_PINCH_POSE, device_id::LEFT_POKE, device_id::RIGHT_PINCH_POSE, device_id::RIGHT_POKE});
		}

		if (eye_gaze_enabled)
			ids.emplace_back(device_id::EYE_GAZE);

		for (auto id: ids)
		{
			if (XrSpace space = application::space(device_to_space(id)))
				spaces[id] = space;
			else
				spdlog::warn("Missing space for device {}", magic_enum::enum_name(id));
		}
	}

	XrSpace view_space = application::space(xr::spaces::view);

	// poses sent to the PC are located against this space instead of xr::spaces::world
	// directly, so the configured player height offset applies uniformly to the head, hands
	// and body. It shares xr::spaces::world's STAGE origin, translated by -offset: locating a
	// pose in it therefore reports that pose offset up by +offset, i.e. increases perceived
	// height.
	auto make_height_offset_space = [&](float offset) {
		return session.create_reference_space(XR_REFERENCE_SPACE_TYPE_STAGE, {{0, 0, 0, 1}, {0, -offset, 0}});
	};
	float applied_height_offset = config.get_height_offset();
	xr::space height_offset_space = make_height_offset_space(applied_height_offset);
	XrSpace world_space = application::space(xr::spaces::world);
	auto locate_eye_gaze = [&](XrTime time) {
		// Eye gaze uses view pose as the origin.
		if (application::get_hmd_traits().view_locate)
			return locate_space(device_id::EYE_GAZE, spaces[device_id::EYE_GAZE], view_space, time);

		// Pico headsets fail to locate gaze relative to view.
		return make_eye_gaze_view_relative(
		        locate_space(device_id::EYE_GAZE, spaces[device_id::EYE_GAZE], world_space, time),
		        locate_space(device_id::EYE_GAZE, view_space, world_space, time));
	};

	from_headset::tracking tracking;
	std::vector<from_headset::hand_tracking> hands;
	std::vector<std::variant<from_headset::meta_body, from_headset::bd_body, from_headset::htc_body>> body;
	std::vector<XrView> views;

	std::vector<serialization_packet> packets;

	const bool hand_tracking = config.check_feature(feature::hand_tracking);
	std::optional<xr::hand_tracker> left_hand;
	std::optional<xr::hand_tracker> right_hand;

	// Hybrid hands: keep controllers and camera hand tracking running together
	PFN_xrResumeSimultaneousHandsAndControllersTrackingMETA resume_hybrid = nullptr;
	PFN_xrPauseSimultaneousHandsAndControllersTrackingMETA pause_hybrid = nullptr;
	bool hybrid_active = false;
	xr::wrist_anchor left_anchor;
	xr::wrist_anchor right_anchor;
	xr::finger_assist left_fingers;
	xr::finger_assist right_fingers;
	std::array<held_controller, 2> held;
	if (hand_tracking and instance.has_extension(XR_META_SIMULTANEOUS_HANDS_AND_CONTROLLERS_EXTENSION_NAME))
	{
		XrSystemSimultaneousHandsAndControllersPropertiesMETA hybrid_properties{
		        .type = XR_TYPE_SYSTEM_SIMULTANEOUS_HANDS_AND_CONTROLLERS_PROPERTIES_META,
		};
		XrSystemProperties properties{
		        .type = XR_TYPE_SYSTEM_PROPERTIES,
		        .next = &hybrid_properties,
		};
		if (XR_SUCCEEDED(xrGetSystemProperties(instance, system, &properties)) and hybrid_properties.supportsSimultaneousHandsAndControllers)
		{
			resume_hybrid = instance.get_proc<PFN_xrResumeSimultaneousHandsAndControllersTrackingMETA>("xrResumeSimultaneousHandsAndControllersTrackingMETA");
			pause_hybrid = instance.get_proc<PFN_xrPauseSimultaneousHandsAndControllersTrackingMETA>("xrPauseSimultaneousHandsAndControllersTrackingMETA");
		}
		spdlog::info("Hybrid hands: {}", resume_hybrid ? "supported" : "not supported by this headset");
	}

	const bool face_tracking = config.check_feature(feature::face_tracking);
	xr::face_tracker face_tracker;

	const bool body_tracking = config.check_feature(feature::body_tracking);
	xr::body_tracker body_tracker;

	locate_spaces_functor locate_spaces{instance, height_offset_space};

	on_interaction_profile_changed({});

	decltype(to_headset::tracking_control::pattern) pattern;
	size_t pattern_position = 0;

	XrDuration frame_duration{};
	XrTime pattern_begin = instance.now();

	// After a while without moving, the headset decides a controller is put down and reports a
	// hand profile instead. The game must keep seeing the controller: the last controller profile
	// is kept, and the poses come from the camera tracked wrist and the grip offset measured
	// while the controller was held.
	auto keep_controller_mode = [&] {
		for (int h = 0; h < 2; ++h)
		{
			auto & state = held[h];
			auto & tracker = h ? right_hand : left_hand;
			auto & anchor = h ? right_anchor : left_anchor;
			const auto grip_id = h ? device_id::RIGHT_GRIP : device_id::LEFT_GRIP;
			const auto profile = interaction_profiles[h].load();

			if (touch_family(profile))
				state.last_controller = profile;

			bool want = hybrid_active and tracker and anchor.has_offset() and touch_family(state.last_controller) and
			            (profile == interaction_profile::ext_hand_interaction_ext or
			             profile == interaction_profile::khr_simple_controller or
			             profile == interaction_profile::none);

			xr::hand_tracker::located_hand located;
			if (want)
			{
				located = tracker->locate(height_offset_space, tracking.timestamp);
				want = located.joints and
				       (located.joints->at(XR_HAND_JOINT_WRIST_EXT).first.locationFlags & (XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT)) == (XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);
			}

			if (want != state.stand_in)
				spdlog::info("Hybrid hands: {} hand {} (profile {}, last controller {})",
				             h ? "right" : "left",
				             want ? "controller kept while the headset reports hands" : "back to the reported controller state",
				             magic_enum::enum_name(profile),
				             magic_enum::enum_name(state.last_controller));
			state.stand_in = want;

			if (want)
			{
				tracking.interaction_profiles[h] = state.last_controller;

				const auto & [wrist, wrist_velocity] = located.joints->at(XR_HAND_JOINT_WRIST_EXT);
				const XrPosef grip = anchor.grip_from_wrist(wrist.pose);
				const bool has_velocity = wrist_velocity.velocityFlags & XR_SPACE_VELOCITY_LINEAR_VALID_BIT and wrist_velocity.velocityFlags & XR_SPACE_VELOCITY_ANGULAR_VALID_BIT;

				for (auto & pose: tracking.device_poses)
				{
					if (hand_of(pose.device) != h)
						continue;
					if (pose.device == grip_id)
						pose.pose = grip;
					else if (auto it = state.relative_to_grip.find(pose.device); it != state.relative_to_grip.end())
						pose.pose = xr::pose_from_relative(grip, it->second);
					else
						continue;

					pose.flags = from_headset::pose_flags::orientation_valid | from_headset::pose_flags::position_valid |
					             from_headset::pose_flags::orientation_tracked | from_headset::pose_flags::position_tracked;
					pose.linear_velocity = {};
					pose.angular_velocity = {};
					if (has_velocity)
					{
						pose.linear_velocity = wrist_velocity.linearVelocity;
						pose.angular_velocity = wrist_velocity.angularVelocity;
						pose.flags |= from_headset::pose_flags::linear_velocity_valid | from_headset::pose_flags::angular_velocity_valid;
					}
				}
			}
			else if (hybrid_active and touch_family(profile))
			{
				// Controller in hand: remember where the other poses are relative to the grip
				XrSpaceLocation grip_location{.type = XR_TYPE_SPACE_LOCATION};
				const XrSpaceLocationFlags valid = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
				if (XR_SUCCEEDED(xrLocateSpace(spaces[grip_id], height_offset_space, tracking.timestamp, &grip_location)) and (grip_location.locationFlags & valid) == valid)
				{
					const uint8_t needed = from_headset::pose_flags::orientation_valid | from_headset::pose_flags::position_valid;
					for (const auto & pose: tracking.device_poses)
						if (hand_of(pose.device) == h and pose.device != grip_id and (pose.flags & needed) == needed)
							state.relative_to_grip[pose.device] = xr::pose_relative_to(grip_location.pose, pose.pose);
				}
			}
		}
	};

	bool hybrid_wanted = config.hybrid_hands;
	auto update_hand_trackers = [&] {
		if (not hand_tracking)
			return;

		// Requested every time, so it recovers if the runtime dropped it
		if (resume_hybrid and hybrid_wanted)
		{
			XrSimultaneousHandsAndControllersTrackingResumeInfoMETA info{
			        .type = XR_TYPE_SIMULTANEOUS_HANDS_AND_CONTROLLERS_TRACKING_RESUME_INFO_META,
			};
			XrResult res = resume_hybrid(session, &info);
			if (XR_SUCCEEDED(res) != hybrid_active)
				spdlog::info("Hybrid hands resume: {}", xr::to_string(res));
			hybrid_active = XR_SUCCEEDED(res);
		}
		else if (hybrid_active)
		{
			XrSimultaneousHandsAndControllersTrackingPauseInfoMETA info{
			        .type = XR_TYPE_SIMULTANEOUS_HANDS_AND_CONTROLLERS_TRACKING_PAUSE_INFO_META,
			};
			pause_hybrid(session, &info);
			hybrid_active = false;
		}

		std::array data_sources = {
		        XR_HAND_TRACKING_DATA_SOURCE_UNOBSTRUCTED_EXT,
		        XR_HAND_TRACKING_DATA_SOURCE_CONTROLLER_EXT,
		};
		// Only camera tracked hands: poses the headset makes up from the controller look like
		// Half-Life: Alyx hands in the game and replace its own finger poses
		const auto wanted_sources = std::span(data_sources).first(1);

		if (std::ranges::contains(pattern, device_id::LEFT_HAND, &to_headset::tracking_control::sample::device))
		{
			if (not left_hand)
				left_hand = session.create_hand_tracker(XR_HAND_LEFT_EXT, wanted_sources);
		}
		else
			left_hand.reset();

		if (std::ranges::contains(pattern, device_id::RIGHT_HAND, &to_headset::tracking_control::sample::device))
		{
			if (not right_hand)
				right_hand = session.create_hand_tracker(XR_HAND_RIGHT_EXT, wanted_sources);
		}
		else
			right_hand.reset();
	};

	while (state_ != state::shutdown)
	{
		try
		{
			if (float offset = config.get_height_offset(); offset != applied_height_offset)
			{
				applied_height_offset = offset;
				height_offset_space = make_height_offset_space(applied_height_offset);
				locate_spaces = locate_spaces_functor{instance, height_offset_space};
			}

			// The setting can be changed while streaming
			if (config.hybrid_hands != hybrid_wanted)
			{
				hybrid_wanted = config.hybrid_hands;
				left_hand.reset();
				right_hand.reset();
				update_hand_trackers();
			}

			if (pattern_position == pattern.size())
			{
				// Upper limit to 200FPS
				frame_duration = std::max<XrDuration>(5'000'000, display_time_period);
				// Wait for next frame
				XrTime now = instance.now();
				pattern_begin = display_time_phase + (std::max(pattern_begin + frame_duration, now) / frame_duration) * frame_duration;
				std::this_thread::sleep_for(std::chrono::nanoseconds(pattern_begin - now));

				pattern_position = 0;
				// Check if a new pattern has been received
				if (auto locked = tracking_control.lock(); pattern.empty() or not locked->pattern.empty())
				{
					pattern.clear();
					std::swap(pattern, locked->pattern);
					pattern_position = 0;

					// Ensure head tracking is always done
					if (not std::ranges::contains(pattern, device_id::HEAD, &to_headset::tracking_control::sample::device))
						pattern.push_back({.device = device_id::HEAD});

					update_hand_trackers();

					if (face_tracking)
					{
						if (std::ranges::contains(pattern, device_id::FACE, &to_headset::tracking_control::sample::device))
						{
							if (std::holds_alternative<std::monostate>(face_tracker))
								face_tracker = xr::make_face_tracker(instance, system, session);
						}
						else
							face_tracker.emplace<std::monostate>();
					}

					if (body_tracking)
					{
						if (std::ranges::contains(pattern, device_id::BODY, &to_headset::tracking_control::sample::device))
						{
							if (std::holds_alternative<std::monostate>(body_tracker))
								body_tracker = xr::make_body_tracker(
								        instance,
								        system,
								        session,
								        application::get_generic_trackers());
						}
						else
							body_tracker.emplace<std::monostate>();
					}

					std::ranges::sort(pattern, std::less{}, [frame_duration](const auto & i) { return -i.prediction_ns % frame_duration; });

					spdlog::info("Tracking pattern ({}µs):", frame_duration / 1'000);
					for (const auto & [device, pred]: pattern)
					{
						spdlog::info("\tt+{}µs {} ({}µs)",
						             (frame_duration - (pred % frame_duration)) / 1'000,
						             magic_enum::enum_name(device),
						             pred / 1'000);
					}
				}
			}

			hands.clear();
			body.clear();

			XrTime now = instance.now();
			XrTime t0 = pattern_begin + frame_duration - (pattern[pattern_position].prediction_ns % frame_duration);
			if (t0 > now + 500)
				std::this_thread::sleep_for(std::chrono::nanoseconds(t0 - now));

			bool interaction_profile_changed = this->interaction_profile_changed.exchange(false);

			if (interaction_profile_changed)
				if (auto htc = std::get_if<xr::htc_body_tracker>(&body_tracker))
					htc->update_active();

			const bool emulating_gamepad = using_frame_gamepad();
			tracking.interaction_profiles = {
			        interaction_profiles[0].load(),
			        interaction_profiles[1].load(),
			        interaction_profiles[2].load(),
			};
			if (emulating_gamepad)
			{
				// The server must see only a gamepad, no VR controllers
				tracking.interaction_profiles[0] = interaction_profile::none;
				tracking.interaction_profiles[1] = interaction_profile::none;
				tracking.interaction_profiles[2] = interaction_profile::microsoft_xbox_controller;
			}

			tracking.production_timestamp = t0;
			tracking.timestamp = t0 + pattern[pattern_position].prediction_ns;
			tracking.view_flags = {};
			tracking.state_flags = {};
			tracking.views = {};
			tracking.device_poses.clear();
			tracking.face = {};

			if (recenter_requested.exchange(false))
				tracking.state_flags = wivrn::from_headset::tracking::recentered;

			try
			{
				for (; pattern_position < pattern.size(); ++pattern_position)
				{
					const auto & item = pattern[pattern_position];
					auto at_time = t0 + item.prediction_ns;

					// Don't merge items that are too far from the current one
					if (std::abs(tracking.timestamp - at_time) > 1'000'000)
						break;

					switch (item.device)
					{
						case device_id::HEAD:
							tracking.view_flags = session.locate_views(XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, tracking.timestamp, view_space, views);
							assert(views.size() == tracking.views.size());
							for (auto [i, j]: std::views::zip(views, tracking.views))
							{
								j.pose = i.pose;
								j.fov = i.fov;
							}

							locate_spaces.add_space(item.device, view_space, tracking.timestamp, tracking.device_poses);
							break;
						case wivrn::device_id::LEFT_GRIP:
						case wivrn::device_id::LEFT_AIM:
						case wivrn::device_id::LEFT_PALM:
						case wivrn::device_id::RIGHT_GRIP:
						case wivrn::device_id::RIGHT_AIM:
						case wivrn::device_id::RIGHT_PALM:
						case wivrn::device_id::LEFT_PINCH_POSE:
						case wivrn::device_id::LEFT_POKE:
						case wivrn::device_id::RIGHT_PINCH_POSE:
						case wivrn::device_id::RIGHT_POKE:
							if (not emulating_gamepad)
								locate_spaces.add_space(item.device, spaces[item.device], tracking.timestamp, tracking.device_poses);
							break;
						case wivrn::device_id::EYE_GAZE:
							if (eye_gaze_enabled)
								tracking.device_poses.push_back(locate_eye_gaze(tracking.timestamp));
							break;
						case wivrn::device_id::FACE:
							std::visit(utils::overloaded{
							                   [](std::monostate &) {},
							                   [&](auto & ft) {
								                   ft.get_weights(at_time, tracking.face.emplace<typename std::remove_reference_t<decltype(ft)>::packet_type>());
							                   },
							           },
							           face_tracker);
							break;
						case wivrn::device_id::LEFT_HAND:
							if (left_hand)
							{
								auto hand = locate_hands(*left_hand, height_offset_space, t0, at_time, spaces[device_id::LEFT_GRIP], hybrid_active ? &left_anchor : nullptr, left_fingers);
								if (not emulating_gamepad or hand.hand != from_headset::hand_tracking::hand_id::left_controller)
									hands.emplace_back(std::move(hand));
							}
							break;
						case wivrn::device_id::RIGHT_HAND:
							if (right_hand)
							{
								auto hand = locate_hands(*right_hand, height_offset_space, t0, at_time, spaces[device_id::RIGHT_GRIP], hybrid_active ? &right_anchor : nullptr, right_fingers);
								if (not emulating_gamepad or hand.hand != from_headset::hand_tracking::hand_id::right_controller)
									hands.emplace_back(std::move(hand));
							}
							break;
						case wivrn::device_id::BODY:
							std::visit(utils::overloaded{
							                   [](std::monostate &) {},
							                   [&](auto & b) {
								                   auto packet = b.locate_spaces(at_time, height_offset_space);
								                   packet.timestamp = at_time;
								                   packet.production_timestamp = tracking.production_timestamp;
								                   body.push_back(packet);
							                   },
							           },
							           body_tracker);
							break;
						default:
							break;
					}
				}
				locate_spaces.resolve(session, tracking.timestamp, tracking.device_poses);
				keep_controller_mode();
			}
			catch (const std::system_error & e)
			{
				if (e.code().category() != xr::error_category() or
				    e.code().value() != XR_ERROR_TIME_INVALID)
					throw;
			}

			if (auto fb = std::get_if<xr::fb_body_tracker>(&body_tracker); fb and fb->should_send_skeleton())
			{
				try
				{
					network_session->send_control(fb->get_skeleton());
				}
				catch (std::exception & e)
				{
					spdlog::warn("Failed to send body skeleton: {}", e.what());
				}
			}

			packets.resize(std::max(packets.size(), 1 + hands.size() + body.size()));
			size_t packet_count = 0;

			if (not(tracking.device_poses.empty() and std::holds_alternative<std::monostate>(tracking.face)))
			{
				auto & packet = packets[packet_count++];
				packet.clear();
				wivrn_session::stream_socket_t::serialize(packet, tracking);
			}

			for (const auto & i: hands)
			{
				auto & packet = packets[packet_count++];
				packet.clear();
				wivrn_session::stream_socket_t::serialize(packet, i);
			}
			for (const auto & i: body)
			{
				auto & packet = packets[packet_count++];
				packet.clear();
				std::visit(utils::overloaded{
				                   [&](auto & p) {
					                   wivrn_session::stream_socket_t::serialize(packet, p);
				                   },
				           },
				           i);
			}

			network_session->send_stream(std::span(packets.data(), packet_count));

			XrTime old = scheduled_derived_pose;
			if (old and now > old and not emulating_gamepad)
			{
				send_derived_pose();
				scheduled_derived_pose.compare_exchange_strong(old, 0);
			}
		}
		catch (std::exception & e)
		{
			spdlog::info("Exception in tracking thread, exiting: {}", e.what());
			exit();
		}
	}

	if (hybrid_active)
	{
		XrSimultaneousHandsAndControllersTrackingPauseInfoMETA info{
		        .type = XR_TYPE_SIMULTANEOUS_HANDS_AND_CONTROLLERS_TRACKING_PAUSE_INFO_META,
		};
		pause_hybrid(session, &info);
	}
}

void scenes::stream::operator()(to_headset::tracking_control && packet)
{
	*tracking_control.lock() = std::move(packet);
}

static device_id derived_from(device_id target)
{
	switch (target)
	{
		case device_id::LEFT_AIM:
		case device_id::LEFT_PALM:
		case device_id::LEFT_PINCH_POSE:
		case device_id::LEFT_POKE:
			return device_id::LEFT_GRIP;
		case device_id::RIGHT_AIM:
		case device_id::RIGHT_PALM:
		case device_id::RIGHT_PINCH_POSE:
		case device_id::RIGHT_POKE:
			return device_id::RIGHT_GRIP;
		default:
			assert(false);
			__builtin_unreachable();
	}
}

void scenes::stream::on_interaction_profile_changed(const XrEventDataInteractionProfileChanged &)
{
	interaction_profile_changed = true;
	std::array path = {
	        "/user/hand/left",
	        "/user/hand/right",
	        "/user/gamepad",
	};
#define DO_PROFILE(vendor, name)                                                \
	if (profile == "/interaction_profiles/" #vendor "/" #name)              \
	{                                                                       \
		interaction_profiles[i] = interaction_profile::vendor##_##name; \
		continue;                                                       \
	}

	for (size_t i = 0; i < path.size(); ++i)
	{
		try
		{
			auto profile = session.get_current_interaction_profile(path[i]);
			spdlog::info("interaction profile for {}: {}", path[i], profile);
			DO_PROFILE(khr, simple_controller)
			DO_PROFILE(ext, hand_interaction_ext)
			DO_PROFILE(bytedance, pico_neo3_controller)
			DO_PROFILE(bytedance, pico4_controller)
			DO_PROFILE(bytedance, pico4s_controller)
			DO_PROFILE(bytedance, pico_g3_controller)
			DO_PROFILE(google, daydream_controller)
			DO_PROFILE(hp, mixed_reality_controller)
			DO_PROFILE(htc, vive_controller)
			DO_PROFILE(htc, vive_cosmos_controller)
			DO_PROFILE(htc, vive_focus3_controller)
			DO_PROFILE(htc, vive_pro)
			DO_PROFILE(ml, ml2_controller)
			DO_PROFILE(microsoft, motion_controller)
			DO_PROFILE(microsoft, xbox_controller)
			DO_PROFILE(oculus, go_controller)
			DO_PROFILE(oculus, touch_controller)
			DO_PROFILE(meta, touch_pro_controller)
			DO_PROFILE(meta, touch_plus_controller)
			DO_PROFILE(meta, touch_controller_rift_cv1)
			DO_PROFILE(meta, touch_controller_quest_1_rift_s)
			DO_PROFILE(meta, touch_controller_quest_2)
			DO_PROFILE(yvr, touch_controller_yvr)
			DO_PROFILE(samsung, odyssey_controller)
			DO_PROFILE(valve, index_controller)
			DO_PROFILE(valve, frame_controller_valve)

			// FIXME: remove once support for pre-1.1 profiles is dropped
			if (profile == "/interaction_profiles/facebook/touch_controller_pro")
			{
				interaction_profiles[i] = interaction_profile::meta_touch_pro_controller;
				continue;
			}
			if (profile == "/interaction_profiles/meta/touch_controller_plus")
			{
				interaction_profiles[i] = interaction_profile::meta_touch_plus_controller;
				continue;
			}
			spdlog::warn("unknown interaction profile {}", profile);
		}
		catch (std::exception & e)
		{
			spdlog::warn("Failed to get current interaction profile: {}", e.what());
		}
		interaction_profiles[i] = interaction_profile::none;
	}

	// Wait for runtime to know about the controllers before sending data
	scheduled_derived_pose = instance.now() + 1'000'000'000;
}

void scenes::stream::send_derived_pose()
{
	auto now = instance.now();
	for (device_id target: {
	             device_id::LEFT_AIM,
	             device_id::LEFT_PALM,
	             device_id::LEFT_PINCH_POSE,
	             device_id::LEFT_POKE,
	             device_id::RIGHT_AIM,
	             device_id::RIGHT_PALM,
	             device_id::RIGHT_PINCH_POSE,
	             device_id::RIGHT_POKE,
	     })
	{
		// don't do derived poses for hand interaction
		const bool right = (target >= device_id::RIGHT_GRIP && target <= device_id::RIGHT_PALM) || target == device_id::RIGHT_PINCH_POSE || target == device_id::RIGHT_POKE;
		if (interaction_profiles[right] == interaction_profile::ext_hand_interaction_ext)
			continue;

		auto source = derived_from(target);
		auto source_space = application::space(device_to_space(source));
		auto target_space = application::space(device_to_space(target));

		if (not(source_space and target_space))
		{
			// This may happen if the runtime does not support palm ext
			// check if we have a device specific offset
			if (not application::get_hmd_traits().hand_interaction_grip_surface)
			{
				switch (target)
				{
					case device_id::LEFT_PALM:
					case device_id::RIGHT_PALM: {
						glm::quat q(glm::vec3(glm::radians(-60.), 0, 0));
						network_session->send_control(from_headset::derived_pose{
						        .source = source,
						        .target = target,
						        .relation = {
						                .orientation = {
						                        .x = q.x,
						                        .y = q.y,
						                        .z = q.z,
						                        .w = q.w,
						                },
						        },
						});
					}
					break;
					default:
						break;
				}
			}
		}
		else
		{
			if (auto pose = locate_space(target, target_space, source_space, now);
			    pose.flags & from_headset::pose_flags::position_valid and pose.flags & from_headset::pose_flags::orientation_valid)
			{
				network_session->send_control(from_headset::derived_pose{
				        .source = source,
				        .target = target,
				        .relation = pose.pose,
				});
			}
			else
			{
				// source == target means that the pose cannot be derived
				network_session->send_control(from_headset::derived_pose{
				        .source = target,
				        .target = target,
				});
			}
		}
	}
}
